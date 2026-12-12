import hashlib
import json
import time
from contextlib import suppress
from datetime import UTC, datetime
from uuid import uuid4

import psycopg
import structlog

from ingest_docs.config import IngestDocsSettings
from ingest_docs.models import (
    DocSource,
    IngestManifest,
    IngestRunResult,
    ManifestDocument,
    RunStatus,
    SourceBatch,
    SourceItem,
    SourceRequest,
)
from ingest_docs.sources import get_source_fetcher, resolve_source_targets
from ingest_docs.storage import (
    artifact_relative_paths,
    build_manifest_document,
    compute_sha256,
    finalize_ingest_run,
    insert_ingest_run,
    quarantine_payload,
    store_and_persist_document,
    validate_document_bytes,
    write_manifests,
)
from sourcetrace_platform.config import collect_secret_values
from sourcetrace_platform.logging import configure_logging, redact_secrets
from sourcetrace_platform.runs import RunContext, track_run


class _RunFailedSignal(Exception):
    """Internal control-flow signal so track_run records platform.pipeline_runs status='failed'."""


def _compute_config_hash(
    *,
    doc_source: DocSource,
    seed: int,
    ciks: tuple[str, ...],
    synthetic_count: int,
    edgar_forms: tuple[str, ...],
    edgar_max_per_cik: int,
) -> str:
    payload = json.dumps(
        {
            "doc_source": doc_source,
            "seed": seed,
            "ciks": list(ciks),
            "synthetic_count": synthetic_count,
            "edgar_forms": list(edgar_forms),
            "edgar_max_per_cik": edgar_max_per_cik,
        },
        sort_keys=True,
    ).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def _resolve_status(
    *,
    halted: bool,
    docs_ingested: int,
    docs_skipped_duplicate: int,
    docs_failed: int,
    errors: list[str],
) -> RunStatus:
    has_failures = halted or docs_failed > 0 or bool(errors)
    if not has_failures:
        return "completed"
    if docs_ingested > 0 or docs_skipped_duplicate > 0:
        return "partial"
    return "failed"


def _collect_source_items(
    source_names: tuple[str, ...],
    source_request: SourceRequest,
    settings: IngestDocsSettings,
    logger: structlog.typing.FilteringBoundLogger,
    extra_items: tuple[SourceItem, ...],
) -> tuple[list[SourceItem], bool, int, list[str]]:
    items: list[SourceItem] = list(extra_items)
    halted = False
    edgar_requests = 0
    errors: list[str] = []

    for source_name in source_names:
        fetcher = get_source_fetcher(source_name)
        batch: SourceBatch = fetcher(source_request, settings, logger)
        items.extend(batch.items)
        if source_name == "edgar":
            edgar_requests += batch.requests_made
        if batch.halted:
            halted = True
        errors.extend(batch.errors)

    return items, halted, edgar_requests, errors


def _build_dry_run_result(
    *,
    doc_source: DocSource,
    source_names: tuple[str, ...],
    source_request: SourceRequest,
    settings: IngestDocsSettings,
    extra_items: tuple[SourceItem, ...],
) -> IngestRunResult:
    start_mono = time.monotonic()
    logger = configure_logging("ingest_docs", settings)
    run_id = uuid4()
    items, halted, edgar_requests, errors = _collect_source_items(
        source_names,
        source_request,
        settings,
        logger,
        extra_items,
    )

    docs_attempted = 0
    docs_valid = 0
    docs_skipped_duplicate = 0
    docs_failed = 0
    manifest_docs: list[ManifestDocument] = []
    seen_doc_ids: set[str] = set()

    for item in items:
        docs_attempted += 1
        try:
            page_count = validate_document_bytes(item)
        except ValueError as exc:
            docs_failed += 1
            errors.append(f"{item.filename}: {exc}")
            continue

        doc_id = compute_sha256(item.raw_bytes)
        if doc_id in seen_doc_ids:
            docs_skipped_duplicate += 1
            continue
        seen_doc_ids.add(doc_id)

        rel_file_path, rel_truth_path = artifact_relative_paths(item, doc_id)
        manifest_docs.append(
            build_manifest_document(
                doc_id=doc_id,
                doc_type=item.doc_type,
                mime_type=item.mime_type,
                rel_file_path=rel_file_path,
                rel_truth_path=rel_truth_path,
                byte_size=len(item.raw_bytes),
                page_count=page_count,
                locale_hint=item.locale_hint,
                source_uri=item.source_uri,
                cik=item.cik,
                accession_number=item.accession_number,
                form_type=item.form_type,
                filing_date=item.filing_date,
            )
        )
        docs_valid += 1

    duration_ms = max(1, round((time.monotonic() - start_mono) * 1000))
    avg_rps = round(edgar_requests / (duration_ms / 1000.0), 3) if edgar_requests else 0.0
    status = _resolve_status(
        halted=halted,
        docs_ingested=docs_valid,
        docs_skipped_duplicate=docs_skipped_duplicate,
        docs_failed=docs_failed,
        errors=errors,
    )
    manifest = IngestManifest(
        run_id=run_id,
        doc_source=doc_source,
        status=status,
        seed=source_request.seed if doc_source != "edgar" else None,
        generated_at=datetime.now(UTC),
        documents=manifest_docs,
    )
    return IngestRunResult(
        run_id=run_id,
        doc_source=doc_source,
        status=status,
        docs_attempted=docs_attempted,
        docs_ingested=docs_valid,
        docs_skipped_duplicate=docs_skipped_duplicate,
        docs_failed=docs_failed,
        edgar_requests_total=edgar_requests,
        avg_req_per_sec=avg_rps,
        run_duration_ms=duration_ms,
        manifest_path=None,
        latest_manifest_path=None,
        manifest=manifest,
        dry_run=True,
    )


def _record_run_metrics(
    ctx: RunContext,
    *,
    docs_attempted: int,
    docs_ingested: int,
    docs_skipped_duplicate: int,
    docs_failed: int,
    edgar_requests: int,
    avg_rps: float,
    duration_ms: int,
) -> None:
    ctx.set_metric("docs_attempted", docs_attempted)
    ctx.set_metric("docs_ingested", docs_ingested)
    ctx.set_metric("docs_skipped_duplicate", docs_skipped_duplicate)
    ctx.set_metric("docs_failed", docs_failed)
    ctx.set_metric("edgar_requests_total", edgar_requests)
    ctx.set_metric("avg_req_per_sec", avg_rps)
    ctx.set_metric("run_duration_ms", duration_ms)


def _execute_tracked_run(
    ctx: RunContext,
    *,
    canonical_source: DocSource,
    source_names: tuple[str, ...],
    source_request: SourceRequest,
    settings: IngestDocsSettings,
    logger: structlog.typing.FilteringBoundLogger,
    run_seed: int | None,
    extra_items: tuple[SourceItem, ...],
    start_mono: float,
) -> IngestRunResult:
    ingest_root = settings.ingest_root()
    docs_attempted = 0
    docs_ingested = 0
    docs_skipped_duplicate = 0
    docs_failed = 0

    try:
        items, halted, edgar_requests, errors = _collect_source_items(
            source_names,
            source_request,
            settings,
            logger,
            extra_items,
        )
        manifest_docs: list[ManifestDocument] = []
        seen_doc_ids: set[str] = set()

        for item in items:
            docs_attempted += 1
            try:
                page_count = validate_document_bytes(item)
            except ValueError as exc:
                docs_failed += 1
                errors.append(f"{item.filename}: {exc}")
                quarantine_path = quarantine_payload(ingest_root, ctx.run_id, item, exc)
                logger.warning(
                    "document_quarantined",
                    run_id=str(ctx.run_id),
                    filename=item.filename,
                    quarantine_path=str(quarantine_path),
                    error=str(exc),
                )
                continue

            doc_id = compute_sha256(item.raw_bytes)
            if doc_id in seen_doc_ids:
                docs_skipped_duplicate += 1
                continue

            stored = store_and_persist_document(
                settings,
                ingest_root=ingest_root,
                run_id=ctx.run_id,
                item=item,
                doc_id=doc_id,
                page_count=page_count,
            )
            if stored.doc_id in seen_doc_ids:
                docs_skipped_duplicate += 1
                continue
            seen_doc_ids.add(stored.doc_id)

            if stored.outcome == "inserted":
                docs_ingested += 1
            else:
                docs_skipped_duplicate += 1

            manifest_docs.append(
                build_manifest_document(
                    doc_id=stored.doc_id,
                    doc_type=stored.doc_type,
                    mime_type=stored.mime_type,
                    rel_file_path=stored.file_path,
                    rel_truth_path=stored.ground_truth_path,
                    byte_size=stored.byte_size,
                    page_count=stored.page_count,
                    locale_hint=stored.locale_hint,
                    source_uri=stored.source_uri,
                    cik=stored.cik,
                    accession_number=stored.accession_number,
                    form_type=stored.form_type,
                    filing_date=stored.filing_date,
                )
            )

        status = _resolve_status(
            halted=halted,
            docs_ingested=docs_ingested,
            docs_skipped_duplicate=docs_skipped_duplicate,
            docs_failed=docs_failed,
            errors=errors,
        )
        duration_ms = max(1, round((time.monotonic() - start_mono) * 1000))
        avg_rps = round(edgar_requests / (duration_ms / 1000.0), 3) if edgar_requests else 0.0

        manifest = IngestManifest(
            run_id=ctx.run_id,
            doc_source=canonical_source,
            status=status,
            seed=run_seed,
            generated_at=datetime.now(UTC),
            documents=manifest_docs,
        )
        run_manifest_path, latest_manifest_path = write_manifests(ingest_root, manifest)
        finalize_ingest_run(
            settings,
            run_id=ctx.run_id,
            status=status,
            docs_attempted=docs_attempted,
            docs_ingested=docs_ingested,
            docs_skipped_duplicate=docs_skipped_duplicate,
            docs_failed=docs_failed,
            error_summary=errors or None,
        )
        _record_run_metrics(
            ctx,
            docs_attempted=docs_attempted,
            docs_ingested=docs_ingested,
            docs_skipped_duplicate=docs_skipped_duplicate,
            docs_failed=docs_failed,
            edgar_requests=edgar_requests,
            avg_rps=avg_rps,
            duration_ms=duration_ms,
        )
        logger.info(
            "ingest_run_finished",
            run_id=str(ctx.run_id),
            status=status,
            docs_attempted=docs_attempted,
            docs_ingested=docs_ingested,
            docs_skipped_duplicate=docs_skipped_duplicate,
            docs_failed=docs_failed,
            edgar_requests_total=edgar_requests,
            run_duration_ms=duration_ms,
        )
    except BaseException as exc:
        redacted = redact_secrets(
            f"{type(exc).__name__}: {exc}",
            collect_secret_values(settings),
        )[:2000]
        with suppress(psycopg.Error):
            finalize_ingest_run(
                settings,
                run_id=ctx.run_id,
                status="failed",
                docs_attempted=docs_attempted,
                docs_ingested=docs_ingested,
                docs_skipped_duplicate=docs_skipped_duplicate,
                docs_failed=docs_failed,
                error_summary=[redacted],
            )
        raise

    if status == "partial":
        ctx.mark_partial()

    return IngestRunResult(
        run_id=ctx.run_id,
        doc_source=canonical_source,
        status=status,
        docs_attempted=docs_attempted,
        docs_ingested=docs_ingested,
        docs_skipped_duplicate=docs_skipped_duplicate,
        docs_failed=docs_failed,
        edgar_requests_total=edgar_requests,
        avg_req_per_sec=avg_rps,
        run_duration_ms=duration_ms,
        manifest_path=str(run_manifest_path),
        latest_manifest_path=(
            str(latest_manifest_path) if latest_manifest_path is not None else None
        ),
        manifest=manifest,
        dry_run=False,
    )


def run_ingest(
    doc_source: str = "all",
    *,
    seed: int = 42,
    ciks: tuple[str, ...] = (),
    synthetic_count: int = 5,
    edgar_forms: tuple[str, ...] = ("10-K", "10-Q"),
    edgar_max_per_cik: int = 2,
    dry_run: bool = False,
    settings: IngestDocsSettings | None = None,
    trigger: str = "cli",
    extra_items: tuple[SourceItem, ...] = (),
) -> IngestRunResult:
    """Execute an ingest-docs run across selected sources with atomic storage and DB ledger."""
    canonical_source, source_names = resolve_source_targets(doc_source)
    resolved_settings = settings if settings is not None else IngestDocsSettings()
    source_request = SourceRequest(
        seed=seed,
        ciks=ciks,
        synthetic_count=synthetic_count,
        edgar_forms=edgar_forms,
        edgar_max_per_cik=edgar_max_per_cik,
    )

    if dry_run:
        return _build_dry_run_result(
            doc_source=canonical_source,
            source_names=source_names,
            source_request=source_request,
            settings=resolved_settings,
            extra_items=extra_items,
        )

    logger = configure_logging("ingest_docs", resolved_settings)
    config_hash = _compute_config_hash(
        doc_source=canonical_source,
        seed=seed,
        ciks=ciks,
        synthetic_count=synthetic_count,
        edgar_forms=edgar_forms,
        edgar_max_per_cik=edgar_max_per_cik,
    )
    run_seed = seed if canonical_source != "edgar" else None
    start_mono = time.monotonic()
    failed_result: IngestRunResult | None = None

    try:
        with track_run("ingest_docs", trigger=trigger, settings=resolved_settings) as ctx:
            insert_ingest_run(
                resolved_settings,
                run_id=ctx.run_id,
                doc_source=canonical_source,
                config_hash=config_hash,
                seed=run_seed,
                started_at=ctx.started_at,
            )
            result = _execute_tracked_run(
                ctx,
                canonical_source=canonical_source,
                source_names=source_names,
                source_request=source_request,
                settings=resolved_settings,
                logger=logger,
                run_seed=run_seed,
                extra_items=extra_items,
                start_mono=start_mono,
            )
            if result.status == "failed":
                failed_result = result
                raise _RunFailedSignal("ingest_docs run completed with zero ingested documents")
            return result
    except _RunFailedSignal:
        assert failed_result is not None
        return failed_result
