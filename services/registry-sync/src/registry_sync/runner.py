import time
from collections.abc import Sequence
from datetime import UTC, date, datetime
from pathlib import Path
from typing import Any, Literal
from uuid import UUID, uuid4

import httpx
import psycopg
import structlog

from registry_sync.config import RegistrySyncSettings, load_watchlist
from registry_sync.models import (
    EntityWatermark,
    RegistrySyncError,
    SourceName,
    SyncStatusValue,
    SyncSummary,
    SyncTarget,
    normalize_cik,
    normalize_company_number,
)
from registry_sync.sources import get_client_telemetry, get_source_handler
from registry_sync.store import (
    finish_sync_status,
    insert_sync_status,
    load_watermarks,
    persist_entity_sync,
)
from sourcetrace_platform.config import collect_secret_values
from sourcetrace_platform.db import get_connection
from sourcetrace_platform.logging import redact_secrets
from sourcetrace_platform.runs import track_run

SourceFilter = Literal["all", "sec_edgar", "companies_house"]
_MAX_ERROR_SUMMARY_LEN = 2000

_logger = structlog.get_logger("registry_sync.runner")


class _RunFailedSignal(Exception):
    """Internal control-flow signal so track_run records platform.pipeline_runs status='failed'."""


def resolve_sync_targets(
    *,
    source: SourceFilter,
    ciks: Sequence[str] = (),
    company_numbers: Sequence[str] = (),
    watchlist_path: Path | None = None,
) -> tuple[list[SyncTarget], frozenset[str]]:
    """Resolve deduplicated sync targets and allowlisted XBRL concepts from flags and watchlist."""
    if source == "companies_house" and ciks:
        raise ValueError("--cik cannot be combined with --source companies_house")
    if source == "sec_edgar" and company_numbers:
        raise ValueError("--company-number cannot be combined with --source sec_edgar")

    watchlist = load_watchlist(watchlist_path)
    allowlisted_concepts = frozenset(watchlist.xbrl_concepts)

    if ciks or company_numbers:
        seen: set[SyncTarget] = set()
        targets: list[SyncTarget] = []
        for raw_cik in ciks:
            target = SyncTarget(source="sec_edgar", external_id=normalize_cik(raw_cik))
            if target not in seen:
                seen.add(target)
                targets.append(target)
        for raw_num in company_numbers:
            target = SyncTarget(
                source="companies_house",
                external_id=normalize_company_number(raw_num),
            )
            if target not in seen:
                seen.add(target)
                targets.append(target)
        return targets, allowlisted_concepts

    return watchlist.to_targets(source_filter=source), allowlisted_concepts


def _ordered_sources(targets: list[SyncTarget]) -> list[SourceName]:
    ordered: list[SourceName] = []
    for target in targets:
        if target.source not in ordered:
            ordered.append(target.source)
    return ordered


def _compute_status(
    *,
    entities_succeeded: int,
    entities_skipped_unchanged: int,
    entities_failed: int,
) -> SyncStatusValue:
    if entities_failed == 0:
        return "completed"
    if entities_succeeded == 0 and entities_skipped_unchanged == 0:
        return "failed"
    return "partial"


def _format_error_entry(
    target: SyncTarget,
    exc: BaseException,
    extra_secrets: tuple[str, ...],
) -> str:
    if isinstance(exc, httpx.HTTPStatusError):
        raw = f"{target.source}:{target.external_id} HTTP {exc.response.status_code}"
    else:
        raw = f"{target.source}:{target.external_id} {type(exc).__name__}: {exc}"
    return redact_secrets(raw, extra_secrets)


def _join_error_summary(errors: list[str]) -> str | None:
    if not errors:
        return None
    joined = "; ".join(errors)
    return joined[:_MAX_ERROR_SUMMARY_LEN]


def run_sync(
    *,
    source: SourceFilter = "all",
    since: date | None = None,
    ciks: Sequence[str] = (),
    company_numbers: Sequence[str] = (),
    dry_run: bool = False,
    settings: RegistrySyncSettings | None = None,
    watchlist_path: Path | None = None,
    trigger: str = "cli",
) -> SyncSummary:
    """Execute a corporate registry sync across configured SEC EDGAR and Companies House targets."""
    resolved_settings = settings if settings is not None else RegistrySyncSettings()
    extra_secrets = collect_secret_values(resolved_settings)
    started_at = datetime.now(UTC)
    start_mono = time.monotonic()

    targets, allowlisted_concepts = resolve_sync_targets(
        source=source,
        ciks=ciks,
        company_numbers=company_numbers,
        watchlist_path=watchlist_path,
    )
    active_sources = _ordered_sources(targets)

    config_snapshot: dict[str, object] = {
        "source": source,
        "since": since.isoformat() if since is not None else None,
        "dry_run": dry_run,
        "target_count": len(targets),
        "xbrl_concepts": sorted(allowlisted_concepts),
        "sec_max_rps": resolved_settings.sec_max_rps,
        "ch_max_per_5min": resolved_settings.ch_max_per_5min,
    }

    entities_succeeded = 0
    entities_skipped_unchanged = 0
    entities_failed = 0
    facts_upserted = 0
    requests_made = 0
    rate_limit_429_count = 0
    errors: list[str] = []

    def _process_targets(
        conn: psycopg.Connection[Any] | None,
        watermarks: dict[tuple[SourceName, str], EntityWatermark],
        run_id: UUID,
    ) -> None:
        nonlocal entities_succeeded, entities_skipped_unchanged, entities_failed
        nonlocal facts_upserted, requests_made, rate_limit_429_count

        for src_name in active_sources:
            handler = get_source_handler(src_name)
            src_targets = [t for t in targets if t.source == src_name]
            with handler.build_client(resolved_settings) as client:
                telemetry = get_client_telemetry(client)
                try:
                    for idx, target in enumerate(src_targets):
                        wm = watermarks.get((target.source, target.external_id))
                        try:
                            result = handler.fetch_entity(
                                client,
                                target.external_id,
                                wm,
                                allowlisted_concepts,
                                since,
                                resolved_settings.max_response_bytes,
                            )
                            if conn is not None:
                                upserted = persist_entity_sync(
                                    conn,
                                    run_id=run_id,
                                    target=target,
                                    result=result,
                                    synced_at=datetime.now(UTC),
                                )
                            else:
                                upserted = len(result.facts)

                            if result.status == "unchanged":
                                entities_skipped_unchanged += 1
                            else:
                                entities_succeeded += 1
                                facts_upserted += upserted
                        except httpx.HTTPStatusError as exc:
                            entities_failed += 1
                            entry = _format_error_entry(target, exc, extra_secrets)
                            errors.append(entry)
                            _logger.warning(
                                "entity_sync_http_error",
                                source=target.source,
                                external_id=target.external_id,
                                status_code=exc.response.status_code,
                            )
                            if handler.abort_remaining_on_429 and exc.response.status_code == 429:
                                remaining = len(src_targets) - (idx + 1)
                                if remaining > 0:
                                    entities_failed += remaining
                                    errors.append(
                                        f"{src_name}: aborted {remaining} remaining entities "
                                        "after 429 exhaustion"
                                    )
                                _logger.warning(
                                    "source_429_abort_remaining",
                                    source=src_name,
                                    aborted_count=remaining,
                                )
                                break
                        except (httpx.HTTPError, RegistrySyncError, psycopg.Error) as exc:
                            entities_failed += 1
                            entry = _format_error_entry(target, exc, extra_secrets)
                            errors.append(entry)
                            _logger.warning(
                                "entity_sync_failed",
                                source=target.source,
                                external_id=target.external_id,
                                error=entry,
                            )
                finally:
                    requests_made += telemetry.requests_made
                    rate_limit_429_count += telemetry.rate_limit_429_count

    if dry_run:
        effective_run_id = uuid4()
        for src_name in active_sources:
            get_source_handler(src_name).validate_credentials(resolved_settings)
        with get_connection("registry_sync", settings=resolved_settings) as conn:
            watermarks = load_watermarks(conn, targets)
        _process_targets(None, watermarks, effective_run_id)
        final_status = _compute_status(
            entities_succeeded=entities_succeeded,
            entities_skipped_unchanged=entities_skipped_unchanged,
            entities_failed=entities_failed,
        )
        duration_ms = round((time.monotonic() - start_mono) * 1000)
        return SyncSummary(
            run_id=effective_run_id,
            source=source,
            status=final_status,
            entities_requested=len(targets),
            entities_succeeded=entities_succeeded,
            entities_skipped_unchanged=entities_skipped_unchanged,
            entities_failed=entities_failed,
            facts_upserted=facts_upserted,
            requests_made=requests_made,
            rate_limit_429_count=rate_limit_429_count,
            duration_ms=duration_ms,
            error_summary=_join_error_summary(errors),
        )

    failed_summary: SyncSummary | None = None
    try:
        with track_run("registry_sync", trigger=trigger, settings=resolved_settings) as run_ctx:
            effective_run_id = run_ctx.run_id
            with get_connection("registry_sync", settings=resolved_settings) as conn:
                insert_sync_status(
                    conn,
                    run_id=effective_run_id,
                    source=source,
                    started_at=started_at,
                    entities_requested=len(targets),
                    config_snapshot=config_snapshot,
                )
                try:
                    for src_name in active_sources:
                        get_source_handler(src_name).validate_credentials(resolved_settings)
                    watermarks = load_watermarks(conn, targets)
                    _process_targets(conn, watermarks, effective_run_id)
                except BaseException as exc:
                    if (
                        not conn.autocommit
                        and conn.info.transaction_status != psycopg.pq.TransactionStatus.IDLE
                    ):
                        conn.rollback()
                    err_text = redact_secrets(f"{type(exc).__name__}: {exc}", extra_secrets)[
                        :_MAX_ERROR_SUMMARY_LEN
                    ]
                    unaccounted_failed = max(
                        entities_failed,
                        len(targets) - entities_succeeded - entities_skipped_unchanged,
                    )
                    finish_sync_status(
                        conn,
                        run_id=effective_run_id,
                        status="failed",
                        finished_at=datetime.now(UTC),
                        entities_succeeded=entities_succeeded,
                        entities_skipped_unchanged=entities_skipped_unchanged,
                        entities_failed=unaccounted_failed,
                        facts_upserted=facts_upserted,
                        requests_made=requests_made,
                        rate_limit_429_count=rate_limit_429_count,
                        error_summary=err_text,
                    )
                    raise

                final_status = _compute_status(
                    entities_succeeded=entities_succeeded,
                    entities_skipped_unchanged=entities_skipped_unchanged,
                    entities_failed=entities_failed,
                )
                error_summary = _join_error_summary(errors)
                finish_sync_status(
                    conn,
                    run_id=effective_run_id,
                    status=final_status,
                    finished_at=datetime.now(UTC),
                    entities_succeeded=entities_succeeded,
                    entities_skipped_unchanged=entities_skipped_unchanged,
                    entities_failed=entities_failed,
                    facts_upserted=facts_upserted,
                    requests_made=requests_made,
                    rate_limit_429_count=rate_limit_429_count,
                    error_summary=error_summary,
                )

            duration_ms = round((time.monotonic() - start_mono) * 1000)
            run_ctx.set_metric("source", source)
            run_ctx.set_metric("dry_run", False)
            run_ctx.set_metric("entities_requested", len(targets))
            run_ctx.set_metric("entities_succeeded", entities_succeeded)
            run_ctx.set_metric("entities_skipped_unchanged", entities_skipped_unchanged)
            run_ctx.set_metric("entities_failed", entities_failed)
            run_ctx.set_metric("facts_upserted", facts_upserted)
            run_ctx.set_metric("requests_made", requests_made)
            run_ctx.set_metric("rate_limit_429_count", rate_limit_429_count)
            run_ctx.set_metric("duration_ms", duration_ms)

            summary = SyncSummary(
                run_id=effective_run_id,
                source=source,
                status=final_status,
                entities_requested=len(targets),
                entities_succeeded=entities_succeeded,
                entities_skipped_unchanged=entities_skipped_unchanged,
                entities_failed=entities_failed,
                facts_upserted=facts_upserted,
                requests_made=requests_made,
                rate_limit_429_count=rate_limit_429_count,
                duration_ms=duration_ms,
                error_summary=error_summary,
            )
            if final_status == "partial":
                run_ctx.mark_partial()
            elif final_status == "failed":
                failed_summary = summary
                raise _RunFailedSignal(
                    error_summary or "All requested registry-sync entities failed"
                )
            return summary
    except _RunFailedSignal:
        assert failed_summary is not None
        return failed_summary
