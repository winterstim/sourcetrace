import time
from collections.abc import Sequence
from decimal import Decimal
from pathlib import Path
from uuid import UUID

import psycopg
from pydantic import TypeAdapter
from pydantic_settings import BaseSettings, SettingsConfigDict

from core_verify import (
    DEFAULT_HTML_PAGE_MAX_CHARS,
    DocumentParseError,
    FieldCandidate,
    ReasonCode,
    VerificationReport,
    verify_extraction,
)
from extract.config import ExtractSettings
from extract.doc_types import UnknownDocTypeError, get_doc_type
from extract.engine import extract_document, parse_verified_document
from extract.errors import ExtractInputError
from extract.models import (
    DocumentExtractionOutcome,
    DocumentInput,
    ExtractRunSummary,
    ExtractStatusReport,
)
from extract.store import (
    completed_doc_keys,
    fetch_documents_by_ids,
    load_manifest_documents,
    persist_document_extraction,
    query_status_report,
)
from llm_adapter import MissingApiKeyError
from llm_adapter.config import ProviderName
from sourcetrace_platform.config import collect_secret_values
from sourcetrace_platform.logging import configure_logging, redact_secrets
from sourcetrace_platform.paths import artifacts_pages_dir, pages_cache_dir
from sourcetrace_platform.runs import RunContext, RunStatus, track_run

_CANDIDATE_LIST_ADAPTER = TypeAdapter(list[FieldCandidate])
_MAX_ERROR_DETAIL_LEN = 2000


class _VerifyPathSettings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    data_dir: Path = Path("./data")


class _RunFailedSignal(Exception):
    """Internal signal so track_run records status='failed' on all-failed runs."""

    def __init__(self, message: str, summary: ExtractRunSummary) -> None:
        super().__init__(message)
        self.summary = summary


def _resolve_documents(
    settings: ExtractSettings,
    *,
    manifest_path: Path | None,
    doc_ids: Sequence[str],
    doc_type: str | None,
    limit: int | None,
) -> tuple[list[DocumentInput], list[tuple[str, str, str]]]:
    if doc_type is not None:
        get_doc_type(doc_type)
    rejected: list[tuple[str, str, str]] = []

    if doc_ids:
        docs = fetch_documents_by_ids(settings, doc_ids, rejected=rejected)
    elif manifest_path is not None:
        docs = load_manifest_documents(manifest_path, settings, rejected=rejected)
    else:
        docs = load_manifest_documents(
            settings.default_manifest_path(), settings, rejected=rejected
        )

    if doc_type is not None:
        docs = [doc for doc in docs if doc.doc_type == doc_type]
        rejected = [r for r in rejected if r[1] == doc_type]
    if limit is not None:
        if limit < 0:
            raise ValueError(f"limit must be non-negative, got {limit}")
        docs = docs[:limit]
    return docs, rejected


def _resolve_run_status(
    *,
    docs_attempted: int,
    docs_succeeded: int,
    docs_partial: int,
    docs_failed: int,
) -> RunStatus:
    if docs_attempted == 0:
        return "completed"
    if docs_succeeded == 0 and docs_partial == 0 and docs_failed > 0:
        return "failed"
    if docs_partial > 0 or docs_failed > 0:
        return "partial"
    return "completed"


def _record_ctx_metrics(ctx: RunContext, summary: ExtractRunSummary) -> None:
    ctx.set_metric("docs_attempted", summary.docs_attempted)
    ctx.set_metric("docs_succeeded", summary.docs_succeeded)
    ctx.set_metric("docs_partial", summary.docs_partial)
    ctx.set_metric("docs_failed", summary.docs_failed)
    ctx.set_metric("docs_skipped", summary.docs_skipped)
    ctx.set_metric("total_fields", summary.total_fields)
    ctx.set_metric("verified_fields", summary.verified_fields)
    ctx.set_metric("review_fields", summary.review_fields)
    ctx.set_metric("refused_fields", summary.refused_fields)
    ctx.set_metric("ocr_pages", summary.ocr_pages)
    ctx.set_metric("token_input", summary.token_input)
    ctx.set_metric("token_output", summary.token_output)
    ctx.set_metric("cost_usd", float(summary.cost_usd))
    ctx.set_metric("duration_ms", summary.duration_ms)
    ctx.set_metric("verified_citation_rate", summary.verified_citation_rate)
    ctx.set_metric("review_queue_rate", summary.review_queue_rate)
    ctx.set_metric("refusal_rate", summary.refusal_rate)
    ctx.set_metric("ocr_page_rate", summary.ocr_page_rate)
    if summary.status == "partial":
        ctx.mark_partial()


def _build_run_summary(
    *,
    run_id: UUID,
    docs_attempted: int,
    docs_succeeded: int,
    docs_partial: int,
    docs_failed: int,
    outcomes: list[DocumentExtractionOutcome],
    duration_ms: int,
    docs_skipped: int = 0,
) -> ExtractRunSummary:
    total_fields = sum(o.total_fields for o in outcomes)
    verified_fields = sum(len(o.verified_fields) for o in outcomes)
    review_fields = sum(len(o.review_items) for o in outcomes)
    refused_fields = sum(
        sum(1 for item in o.review_items if item.reason_code == ReasonCode.LLM_REFUSED)
        for o in outcomes
    )
    ocr_pages = sum(o.ocr_pages for o in outcomes)
    total_pages = sum(len(o.pages) for o in outcomes)
    token_input = sum(o.token_input for o in outcomes)
    token_output = sum(o.token_output for o in outcomes)
    cost_usd = sum((o.cost_usd for o in outcomes), start=Decimal("0"))
    run_status = _resolve_run_status(
        docs_attempted=docs_attempted,
        docs_succeeded=docs_succeeded,
        docs_partial=docs_partial,
        docs_failed=docs_failed,
    )
    return ExtractRunSummary(
        run_id=run_id,
        status=run_status,
        docs_attempted=docs_attempted,
        docs_succeeded=docs_succeeded,
        docs_partial=docs_partial,
        docs_failed=docs_failed,
        total_fields=total_fields,
        verified_fields=verified_fields,
        review_fields=review_fields,
        refused_fields=refused_fields,
        ocr_pages=ocr_pages,
        total_pages=total_pages,
        token_input=token_input,
        token_output=token_output,
        cost_usd=cost_usd,
        duration_ms=duration_ms,
        verified_citation_rate=(
            round(verified_fields / total_fields, 4) if total_fields > 0 else 0.0
        ),
        review_queue_rate=(round(review_fields / total_fields, 4) if total_fields > 0 else 0.0),
        refusal_rate=(round(refused_fields / total_fields, 4) if total_fields > 0 else 0.0),
        ocr_page_rate=(round(ocr_pages / total_pages, 4) if total_pages > 0 else 0.0),
        document_outcomes=outcomes,
        docs_skipped=docs_skipped,
    )


def _skip_unchanged_documents(
    docs: list[DocumentInput],
    *,
    settings: ExtractSettings,
    extractor_id: str,
) -> tuple[list[DocumentInput], list[DocumentInput]]:
    """Split off documents already extracted to 'completed' for this schema and extractor.

    doc_id is the content hash, so a completed row means the same bytes were fully extracted
    already. Partial and failed documents are not skipped and get retried.
    """
    if not docs:
        return [], []
    done = completed_doc_keys(settings, [d.doc_id for d in docs], extractor_id=extractor_id)
    todo: list[DocumentInput] = []
    skipped: list[DocumentInput] = []
    for doc in docs:
        try:
            schema_version = get_doc_type(doc.doc_type).schema_version
        except UnknownDocTypeError:
            todo.append(doc)
            continue
        (skipped if (doc.doc_id, schema_version) in done else todo).append(doc)
    return todo, skipped


def run_extract(
    *,
    manifest_path: Path | None = None,
    doc_ids: Sequence[str] = (),
    doc_type: str | None = None,
    limit: int | None = None,
    provider: ProviderName | None = None,
    model: str | None = None,
    settings: ExtractSettings | None = None,
    trigger: str = "cli",
    force: bool = False,
) -> ExtractRunSummary:
    """Execute document parsing, LLM extraction, deterministic verification, and persistence.

    Documents already extracted to ``completed`` with the same schema version and extractor are
    skipped before any LLM call unless ``force`` is set.
    """
    resolved_settings = settings if settings is not None else ExtractSettings()
    logger = configure_logging("extract", resolved_settings)
    extra_secrets = collect_secret_values(resolved_settings)
    docs, rejected_docs = _resolve_documents(
        resolved_settings,
        manifest_path=manifest_path,
        doc_ids=doc_ids,
        doc_type=doc_type,
        limit=limit,
    )

    extractor_id = f"{provider or resolved_settings.extract_provider}:" + (
        model or resolved_settings.extract_model
    )
    skipped_docs: list[DocumentInput] = []
    if not force:
        docs, skipped_docs = _skip_unchanged_documents(
            docs, settings=resolved_settings, extractor_id=extractor_id
        )
        for skipped in skipped_docs:
            logger.info(
                "extract_document_skipped_unchanged",
                doc_id=skipped.doc_id,
                doc_type=skipped.doc_type,
                extractor_id=extractor_id,
            )

    start_mono = time.monotonic()

    try:
        with track_run("extract", trigger=trigger, settings=resolved_settings) as ctx:
            outcomes: list[DocumentExtractionOutcome] = []
            docs_succeeded = 0
            docs_partial = 0
            docs_failed = 0

            for rej_id, rej_type, rej_msg in rejected_docs:
                docs_failed += 1
                logger.error(
                    "extract_document_failed",
                    run_id=str(ctx.run_id),
                    doc_id=rej_id,
                    doc_type=rej_type,
                    error=redact_secrets(rej_msg, extra_secrets=extra_secrets)[
                        :_MAX_ERROR_DETAIL_LEN
                    ],
                )

            for position, doc in enumerate(docs):
                try:
                    outcome = extract_document(
                        doc,
                        run_id=ctx.run_id,
                        settings=resolved_settings,
                        provider=provider,
                        model=model,
                    )
                    persist_document_extraction(
                        resolved_settings,
                        run_id=ctx.run_id,
                        outcome=outcome,
                    )
                except MissingApiKeyError:
                    raise
                except (
                    DocumentParseError,
                    UnknownDocTypeError,
                    ExtractInputError,
                    OSError,
                    psycopg.Error,
                ) as exc:
                    docs_failed += 1
                    logger.error(
                        "extract_document_failed",
                        run_id=str(ctx.run_id),
                        doc_id=doc.doc_id,
                        doc_type=doc.doc_type,
                        error=redact_secrets(
                            str(exc),
                            extra_secrets=extra_secrets,
                        )[:_MAX_ERROR_DETAIL_LEN],
                    )
                    continue

                outcomes.append(outcome)
                if outcome.status == "completed":
                    docs_succeeded += 1
                elif outcome.status == "partial":
                    docs_partial += 1
                else:
                    docs_failed += 1
                if outcome.provider_unavailable:
                    # The provider is down for now: do not burn time on the remaining documents.
                    remaining = docs[position + 1 :]
                    docs_failed += len(remaining)
                    for left in remaining:
                        logger.error(
                            "extract_document_skipped_provider_unavailable",
                            run_id=str(ctx.run_id),
                            doc_id=left.doc_id,
                            doc_type=left.doc_type,
                        )
                    break

            duration_ms = max(0, round((time.monotonic() - start_mono) * 1000))
            summary = _build_run_summary(
                run_id=ctx.run_id,
                docs_attempted=len(docs) + len(rejected_docs),
                docs_succeeded=docs_succeeded,
                docs_partial=docs_partial,
                docs_failed=docs_failed,
                outcomes=outcomes,
                duration_ms=duration_ms,
                docs_skipped=len(skipped_docs),
            )
            _record_ctx_metrics(ctx, summary)
            if summary.status == "failed":
                raise _RunFailedSignal("All documents in extract run failed", summary)
            return summary
    except _RunFailedSignal as exc:
        return exc.summary


def _resolve_verify_dirs(settings: ExtractSettings | None) -> tuple[Path, Path]:
    if settings is not None:
        return settings.artifacts_pages_dir(), settings.pages_cache_dir()
    data_dir = _VerifyPathSettings().data_dir
    return artifacts_pages_dir(data_dir), pages_cache_dir(data_dir)


def verify_candidates_file(
    *,
    file_path: Path,
    doc_id: str,
    candidates_path: Path,
    locale_hint: str | None = None,
    settings: ExtractSettings | None = None,
) -> VerificationReport:
    """Parse a document and deterministically verify a JSON list of FieldCandidate items."""
    render_png_dir, cache_dir = _resolve_verify_dirs(settings)
    candidates = _CANDIDATE_LIST_ADAPTER.validate_json(candidates_path.read_text(encoding="utf-8"))
    parsed_doc = parse_verified_document(
        file_path,
        doc_id,
        render_png_dir=render_png_dir,
        cache_dir=cache_dir,
        html_page_max_chars=(
            settings.extract_html_page_max_chars
            if settings is not None
            else DEFAULT_HTML_PAGE_MAX_CHARS
        ),
    )
    return verify_extraction(parsed_doc, candidates, locale_hint=locale_hint)


def get_extract_status(settings: ExtractSettings | None = None) -> ExtractStatusReport:
    """Return aggregate status counts from Postgres and registered document types."""
    resolved_settings = settings if settings is not None else ExtractSettings()
    return query_status_report(resolved_settings)
