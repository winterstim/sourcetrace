import hashlib
import json
import os
import shutil
import time
import uuid
from dataclasses import dataclass, field
from typing import Any

import gspread
import psycopg
import structlog

from report.build_files import swap_directory
from report.config import ReportSettings
from report.gates import GateError, GateFailure, ScanPolicy, check_data, raise_on_failures
from report.manifest import latest_manifest_doc_ids
from report.models import ReportData
from report.repository import load_report_data
from report.sheets import SheetsConfigError
from report.site_data import compute_metrics
from report.tables import build_sheets
from report.targets import select
from report.targets.base import BuildContext
from sourcetrace_platform.config import collect_secret_values
from sourcetrace_platform.db import get_connection
from sourcetrace_platform.runs import RunContext, track_run

_logger = structlog.get_logger("report.build")


@dataclass(slots=True)
class BuildResult:
    publish_key: str
    bundle_bytes: int
    targets: dict[str, str] = field(default_factory=dict)


def _git_sha() -> str | None:
    sha = os.environ.get("GITHUB_SHA")
    return sha[:12] if sha else None


def _record_publish(
    conn: psycopg.Connection[Any],
    *,
    key: str,
    watermark: str,
    targets: dict[str, str],
    bundle_bytes: int,
) -> None:
    conn.execute(
        """
        INSERT INTO report.publish_runs
            (run_id, publish_key, source_watermark, git_sha, targets_status, bundle_bytes)
        VALUES (%s, %s, %s, %s, %s::jsonb, %s)
        ON CONFLICT (publish_key) DO UPDATE
        SET targets_status = EXCLUDED.targets_status,
            git_sha = EXCLUDED.git_sha,
            bundle_bytes = EXCLUDED.bundle_bytes,
            published_at = NOW()
        """,
        (uuid.uuid4(), key, watermark, _git_sha(), json.dumps(targets), bundle_bytes),
    )
    if not conn.autocommit:
        conn.commit()


def _set_metrics(run: RunContext, data: ReportData, bundle_bytes: int, started: float) -> None:
    metrics = compute_metrics(data)
    run.set_metric("verified_extraction_count", metrics.verified_values)
    run.set_metric("citation_bbox_coverage", metrics.bbox_coverage)
    run.set_metric("exact_highlight_count", metrics.exact_highlights)
    run.set_metric("line_highlight_count", metrics.line_highlights)
    run.set_metric("reconciliation_pass_rate", metrics.reconciliation_pass_rate)
    run.set_metric("review_queue_backlog", metrics.review_backlog)
    run.set_metric("html_bundle_mb", round(bundle_bytes / (1024 * 1024), 3))
    run.set_metric("build_duration_ms", round((time.monotonic() - started) * 1000))


def build_report(
    settings: ReportSettings,
    *,
    target: str = "all",
    skip_sheets: bool = False,
    trigger: str = "cli",
) -> BuildResult:
    """Stage every selected target, run all gates, then publish them."""
    started = time.monotonic()
    with track_run("report", trigger, settings=settings) as run:
        with get_connection("report", settings=settings) as conn:
            data = load_report_data(conn)
        in_scope = latest_manifest_doc_ids(settings.manifest_path())
        if in_scope is not None:
            superseded = sorted({f.doc_id for f in data.facts} - in_scope)
            if superseded:
                _logger.warning(
                    "superseded_documents_excluded",
                    count=len(superseded),
                    doc_ids=[doc_id[:12] for doc_id in superseded],
                )
            data = data.restricted_to(in_scope)
        staging = settings.build_dir / "staging"
        if staging.exists():
            shutil.rmtree(staging)
        staging.mkdir(parents=True)
        ctx = BuildContext(
            settings=settings,
            data=data,
            sheets=build_sheets(data, settings.site_base_url),
            staging=staging,
            policy=ScanPolicy(
                secrets=collect_secret_values(settings),
                allowlist=frozenset(settings.scan_allowlist),
            ),
            skip_sheets=skip_sheets,
        )

        statuses: dict[str, str] = {}
        active = []
        for item in select(target):
            reason = item.skip_reason(ctx)
            if reason is None:
                active.append(item)
            else:
                _logger.warning("target_skipped", target=item.name, reason=reason)
                statuses[item.name] = "skipped"

        failures: list[GateFailure] = check_data(
            data, min_verified_values=settings.min_verified_values
        )
        for item in active:
            item.stage(ctx)
        for item in active:
            failures.extend(item.gate(ctx))
        raise_on_failures(failures)

        # Gates above ran for every target; nothing is published or recorded before they pass.
        # Targets publish in registry order, so the Google Sheet (which cannot be rolled back)
        # goes last. The Pages deploy is a separate workflow job that runs after this process,
        # so the Sheet can briefly point at a site that is not deployed yet; that ordering
        # cannot be closed from inside one build.
        sheet_error: gspread.exceptions.APIError | None = None
        for item in active:
            try:
                item.publish(ctx)
            except gspread.exceptions.APIError as exc:
                statuses[item.name] = "failed"
                sheet_error = exc
                _logger.error("target_publish_failed", target=item.name, error=type(exc).__name__)
                continue
            statuses[item.name] = "published"

        fingerprints = [entry for item in active for entry in item.fingerprint(ctx)]
        key = hashlib.sha256(json.dumps(fingerprints).encode("utf-8")).hexdigest()
        with get_connection("report", settings=settings) as conn:
            _record_publish(
                conn,
                key=key,
                watermark=data.source_watermark(),
                targets=statuses,
                bundle_bytes=ctx.bundle_bytes,
            )
        _set_metrics(run, data, ctx.bundle_bytes, started)
        if sheet_error is not None:
            raise sheet_error

    shutil.rmtree(staging, ignore_errors=True)
    return BuildResult(publish_key=key, bundle_bytes=ctx.bundle_bytes, targets=statuses)


__all__ = ["BuildResult", "GateError", "SheetsConfigError", "build_report", "swap_directory"]
