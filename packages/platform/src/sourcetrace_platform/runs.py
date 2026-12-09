import json
import os
import subprocess
import time
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass, field
from datetime import UTC, datetime
from typing import Any, Literal
from uuid import UUID, uuid4

import psycopg
import structlog

from sourcetrace_platform.config import (
    BasePlatformSettings,
    collect_secret_values,
    extract_uri_secrets,
)
from sourcetrace_platform.db import get_connection
from sourcetrace_platform.logging import redact_secrets

RunStatus = Literal["running", "completed", "partial", "failed"]

NEON_WARN_STORAGE_MB = 350.0
_MAX_ERROR_SUMMARY_LEN = 2000

_logger = structlog.get_logger("platform.runs")


@dataclass(slots=True)
class RunContext:
    """In-flight metadata and metrics for a tracked pipeline run."""

    run_id: UUID
    service_name: str
    trigger: str
    started_at: datetime
    status: RunStatus = "running"
    metrics: dict[str, int | float | str | bool] = field(default_factory=dict)

    def set_metric(self, key: str, value: int | float | str | bool) -> None:
        """Set a scalar metric on the current run."""
        self.metrics[key] = value

    def increment_metric(self, key: str, delta: int | float = 1) -> None:
        """Increment a numeric metric on the current run, initializing non-numeric keys."""
        current = self.metrics.get(key, 0)
        if isinstance(current, (int, float)) and not isinstance(current, bool):
            self.metrics[key] = current + delta
        else:
            self.metrics[key] = delta

    def mark_partial(self) -> None:
        """Mark the run outcome as partial instead of completed on normal exit."""
        self.status = "partial"


def is_neon_storage_warning(storage_mb: float) -> bool:
    """Return True when database storage exceeds the warning threshold."""
    return storage_mb > NEON_WARN_STORAGE_MB


def _resolve_git_sha() -> str | None:
    env_sha = os.environ.get("GITHUB_SHA")
    if env_sha:
        return env_sha[:12]
    try:
        result = subprocess.run(
            ["git", "rev-parse", "--short", "HEAD"],
            capture_output=True,
            text=True,
            check=False,
            timeout=2.0,
        )
    except (OSError, subprocess.SubprocessError):
        return None
    sha = result.stdout.strip()
    return sha if result.returncode == 0 and sha else None


def get_neon_storage_mb(conn: psycopg.Connection[Any]) -> float:
    """Return current Postgres database size in megabytes."""
    row = conn.execute(
        "SELECT pg_database_size(current_database())::double precision / (1024.0 * 1024.0)"
    ).fetchone()
    if row is None or row[0] is None:
        return 0.0
    return round(float(row[0]), 2)


def _secrets_for_redaction(
    settings: BasePlatformSettings | None,
    dsn: str | None,
) -> tuple[str, ...]:
    secrets: list[str] = []
    if settings is not None:
        secrets.extend(collect_secret_values(settings))
    if dsn:
        secrets.append(dsn)
        secrets.extend(extract_uri_secrets(dsn))
    return tuple(secrets)


def _finish_run(
    conn: psycopg.Connection[Any],
    *,
    run_id: UUID,
    status: RunStatus,
    metrics: dict[str, int | float | str | bool],
    error_summary: str | None = None,
) -> None:
    conn.execute(
        """
        UPDATE platform.pipeline_runs
        SET status = %s,
            finished_at = %s,
            metrics_json = %s::jsonb,
            error_summary = %s
        WHERE run_id = %s
        """,
        (
            status,
            datetime.now(UTC),
            json.dumps(metrics),
            error_summary,
            run_id,
        ),
    )
    if not conn.autocommit:
        conn.commit()


@contextmanager
def track_run(
    service_name: str,
    trigger: str = "cli",
    *,
    settings: BasePlatformSettings | None = None,
    dsn: str | None = None,
) -> Iterator[RunContext]:
    """Record a pipeline run lifecycle in platform.pipeline_runs with redacted error summaries."""
    resolved_settings = settings
    if resolved_settings is None and dsn is None:
        resolved_settings = BasePlatformSettings()  # type: ignore[call-arg]

    run_id = uuid4()
    started_at = datetime.now(UTC)
    start_mono = time.monotonic()
    git_sha = _resolve_git_sha()
    ctx = RunContext(
        run_id=run_id,
        service_name=service_name,
        trigger=trigger,
        started_at=started_at,
    )

    with get_connection(service_name, dsn=dsn, settings=resolved_settings) as conn:
        conn.execute(
            """
            INSERT INTO platform.pipeline_runs
                (run_id, service_name, status, started_at, git_sha, trigger, metrics_json)
            VALUES (%s, %s, 'running', %s, %s, %s, %s::jsonb)
            """,
            (
                run_id,
                service_name,
                started_at,
                git_sha,
                trigger,
                json.dumps(ctx.metrics),
            ),
        )
        if not conn.autocommit:
            conn.commit()

    extra_secrets = _secrets_for_redaction(resolved_settings, dsn)

    try:
        yield ctx
    except BaseException as exc:
        ctx.status = "failed"
        ctx.metrics.setdefault("duration_ms", round((time.monotonic() - start_mono) * 1000))
        raw_error = f"{type(exc).__name__}: {exc}"
        redacted_error = redact_secrets(raw_error, extra_secrets)[:_MAX_ERROR_SUMMARY_LEN]
        try:
            with get_connection(service_name, dsn=dsn, settings=resolved_settings) as conn:
                _finish_run(
                    conn,
                    run_id=run_id,
                    status="failed",
                    metrics=ctx.metrics,
                    error_summary=redacted_error,
                )
        except psycopg.Error as db_exc:
            _logger.warning(
                "pipeline_run_update_failed",
                service=service_name,
                run_id=str(run_id),
                error=redact_secrets(str(db_exc), extra_secrets),
            )
        raise

    final_status: RunStatus = "partial" if ctx.status == "partial" else "completed"
    ctx.status = final_status
    ctx.metrics.setdefault("duration_ms", round((time.monotonic() - start_mono) * 1000))
    with get_connection(service_name, dsn=dsn, settings=resolved_settings) as conn:
        storage_mb = get_neon_storage_mb(conn)
        ctx.metrics.setdefault("neon_storage_mb", storage_mb)
        if is_neon_storage_warning(storage_mb):
            _logger.warning(
                "neon_storage_warning",
                service=service_name,
                neon_storage_mb=storage_mb,
                threshold_mb=NEON_WARN_STORAGE_MB,
            )
        _finish_run(
            conn,
            run_id=run_id,
            status=final_status,
            metrics=ctx.metrics,
        )
