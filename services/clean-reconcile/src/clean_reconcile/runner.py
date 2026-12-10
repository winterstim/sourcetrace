import time
from datetime import UTC, datetime
from pathlib import Path

import structlog

from clean_reconcile.config import CleanReconcileSettings
from clean_reconcile.loader import (
    compute_batch_id,
    persist_reconciled_batch,
    verify_duckdb_staging,
)
from clean_reconcile.matcher import reconcile_rows
from clean_reconcile.models import CleanReconcileResult, SourceFormat
from clean_reconcile.schemas import get_schema
from clean_reconcile.stager import stage_file
from clean_reconcile.validator import validate_staged_rows
from sourcetrace_platform.db import get_connection
from sourcetrace_platform.logging import configure_logging
from sourcetrace_platform.runs import RunStatus, track_run


def run_reconcile(
    input_path: Path,
    source_format: SourceFormat,
    *,
    settings: CleanReconcileSettings | None = None,
    schema_name: str | None = None,
    locale_hint: str | None = None,
    duckdb_path: Path | None = None,
    trigger: str = "cli",
) -> CleanReconcileResult:
    """Execute end-to-end staging, Pandera validation, entity matching, and conservation load."""
    resolved_settings = settings if settings is not None else CleanReconcileSettings()
    resolved_schema_name = schema_name if schema_name is not None else resolved_settings.schema_name
    schema = get_schema(resolved_schema_name)
    logger: structlog.typing.FilteringBoundLogger = configure_logging(
        "clean_reconcile",
        resolved_settings,
    )
    resolved_locale = locale_hint if locale_hint is not None else resolved_settings.default_locale
    start_mono = time.monotonic()

    with track_run("clean_reconcile", trigger=trigger, settings=resolved_settings) as run_ctx:
        started_at = datetime.now(UTC)
        staging = stage_file(
            input_path,
            source_format,
            duckdb_path=duckdb_path,
            max_input_bytes=resolved_settings.max_input_bytes,
        )
        try:
            verify_duckdb_staging(staging.conn, staging.source_rows)
            validation = validate_staged_rows(
                staging.conn,
                schema=schema,
                locale_hint=resolved_locale,
            )
        finally:
            staging.conn.close()

        batch_id = compute_batch_id(staging.source_sha256, resolved_settings.schema_version)

        with get_connection("clean_reconcile", settings=resolved_settings) as conn:
            registry_entries = schema.fetch_registry_entries(conn)

        match_outcome = reconcile_rows(
            validation.validated,
            registry_entries,
            schema=schema,
            batch_id=batch_id,
            run_id=run_ctx.run_id,
            settings=resolved_settings,
        )

        all_quarantined = sorted(
            [*validation.quarantined, *match_outcome.quarantined],
            key=lambda item: item.source_row_num,
        )

        with get_connection("clean_reconcile", settings=resolved_settings) as conn:
            proof = persist_reconciled_batch(
                conn,
                schema=schema,
                batch_id=batch_id,
                run_id=run_ctx.run_id,
                source_uri=str(input_path),
                source_format=source_format,
                source_sha256=staging.source_sha256,
                schema_version=resolved_settings.schema_version,
                source_rows=staging.source_rows,
                loaded=match_outcome.loaded,
                quarantined=all_quarantined,
                match_breakdown=match_outcome.match_breakdown,
                llm_calls=match_outcome.llm_calls,
                llm_cost_usd=match_outcome.llm_cost_usd,
                started_at=started_at,
            )

        duration_ms = max(0, round((time.monotonic() - start_mono) * 1000))
        quarantine_rate = (
            round(proof.quarantined_rows / proof.source_rows, 4) if proof.source_rows > 0 else 0.0
        )
        final_status: RunStatus = (
            "partial" if proof.source_rows > 0 and proof.loaded_rows == 0 else "completed"
        )
        if final_status == "partial":
            run_ctx.mark_partial()

        run_ctx.set_metric("batch_id", str(batch_id))
        run_ctx.set_metric("schema_name", schema.name)
        run_ctx.set_metric("source_rows", proof.source_rows)
        run_ctx.set_metric("loaded_rows", proof.loaded_rows)
        run_ctx.set_metric("quarantined_rows", proof.quarantined_rows)
        run_ctx.set_metric("conservation_verified", proof.verified)
        run_ctx.set_metric("quarantine_rate", quarantine_rate)
        run_ctx.set_metric("llm_calls", proof.llm_calls)
        run_ctx.set_metric("llm_cost_usd", float(proof.llm_cost_usd))
        run_ctx.set_metric("duration_ms", duration_ms)

        logger.info(
            "clean_reconcile_completed",
            batch_id=str(batch_id),
            run_id=str(run_ctx.run_id),
            schema_name=schema.name,
            source_format=source_format,
            encoding=staging.detected_encoding,
            source_rows=proof.source_rows,
            loaded_rows=proof.loaded_rows,
            quarantined_rows=proof.quarantined_rows,
            conservation_verified=proof.verified,
            quarantine_rate=quarantine_rate,
            llm_calls=proof.llm_calls,
            llm_cost_usd=str(proof.llm_cost_usd),
            duration_ms=duration_ms,
        )

        return CleanReconcileResult(
            batch_id=batch_id,
            run_id=run_ctx.run_id,
            status=final_status,
            source_uri=str(input_path),
            source_format=source_format,
            source_sha256=staging.source_sha256,
            source_rows=proof.source_rows,
            loaded_rows=proof.loaded_rows,
            quarantined_rows=proof.quarantined_rows,
            conservation_verified=proof.verified,
            quarantine_rate=quarantine_rate,
            match_breakdown=proof.match_breakdown,
            quarantine_by_reason=proof.quarantine_by_reason,
            llm_calls=proof.llm_calls,
            llm_cost_usd=proof.llm_cost_usd,
            duration_ms=duration_ms,
            proof=proof,
        )
