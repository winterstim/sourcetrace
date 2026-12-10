import contextlib
import hashlib
import json
import time
from collections.abc import Sequence
from contextlib import nullcontext
from datetime import UTC, datetime
from pathlib import Path
from uuid import uuid4

import psycopg
import structlog

from mcp_bench.cli_runners import (
    DOC_EXECUTION_ERRORS,
    HarnessPreflightError,
    doc_error_result,
    scrub_for_log,
)
from mcp_bench.config import MCPBenchSettings, has_database_url
from mcp_bench.harness import get_driver, normalize_runner_name
from mcp_bench.manifest import LoadedManifest, load_manifest
from mcp_bench.models import (
    BenchmarkSummary,
    DocScore,
    DriverExecutionResult,
    ManifestDocument,
    RunnerComparisonRow,
)
from mcp_bench.scorer import (
    build_runner_summary,
    derive_run_status,
    score_document,
    write_benchmark_artifacts,
)
from mcp_bench.store import (
    compute_run_key,
    finish_bench_run,
    load_verified_doc_scores,
    save_doc_result,
    upsert_bench_run,
)
from sourcetrace_platform.runs import track_run

_logger = structlog.get_logger("mcp_bench.runner")


class _RunFailedSignal(Exception):
    """Internal control-flow signal so track_run records platform.pipeline_runs status='failed'."""


def compute_config_hash(
    *,
    golden_set_id: str,
    runner_name: str,
    model_id: str,
    doc_ids: Sequence[str],
    max_refusals: int,
    max_turns: int,
    repeat_index: int = 1,
    offline: bool = False,
    client_version: str = "",
    scoring_inputs: str = "",
) -> str:
    """Compute a deterministic SHA-256 config digest for run_key idempotency."""
    payload = {
        "golden_set_id": golden_set_id,
        "runner_name": runner_name,
        "model_id": model_id,
        "doc_ids": sorted(doc_ids),
        "max_refusals": max_refusals,
        "max_turns": max_turns,
        "repeat_index": repeat_index,
        "offline": offline,
        "client_version": client_version,
        "scoring_version": 3,
        "scoring_inputs": scoring_inputs,
    }
    encoded = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()[:16]


def _select_documents(
    loaded: LoadedManifest,
    doc_ids: Sequence[str] | None,
) -> list[ManifestDocument]:
    if not doc_ids:
        return list(loaded.manifest.documents)
    if len(set(doc_ids)) != len(doc_ids):
        raise ValueError("Duplicate document selections are not allowed")
    selected: list[ManifestDocument] = []
    for doc_id in doc_ids:
        doc = loaded.docs_by_id.get(doc_id)
        if doc is None:
            raise ValueError(f"Requested doc_id {doc_id!r} not found in manifest")
        selected.append(doc)
    return selected


def run_benchmark(
    manifest_path: Path | None = None,
    *,
    runners: Sequence[str] = ("claude_cli", "codex_cli", "gemini_cli", "muse_api"),
    doc_ids: Sequence[str] | None = None,
    model_override: str | None = None,
    repeats: int = 1,
    offline: bool = False,
    persist_db: bool | None = None,
    output_dir: Path | None = None,
    settings: MCPBenchSettings | None = None,
    trigger: str = "cli",
) -> BenchmarkSummary:
    """Execute benchmark runners against a manifest, score outputs, and write artifacts."""
    if repeats < 1:
        raise ValueError(f"repeats must be >= 1, got {repeats}")

    resolved_settings = settings if settings is not None else MCPBenchSettings()
    resolved_manifest_path = (
        manifest_path if manifest_path is not None else resolved_settings.default_manifest_path
    )
    resolved_output_dir = output_dir if output_dir is not None else resolved_settings.artifacts_dir
    loaded = load_manifest(resolved_manifest_path)
    docs = _select_documents(loaded, doc_ids)
    canonical_runners = [normalize_runner_name(name) for name in runners]

    use_db = has_database_url(resolved_settings) if persist_db is None else persist_db
    if use_db and not has_database_url(resolved_settings):
        raise ValueError("Database persistence requested but DATABASE_URL is not configured")

    run_cm = (
        track_run("mcp_bench", trigger=trigger, settings=resolved_settings)
        if use_db
        else nullcontext(None)
    )

    runner_rows: list[RunnerComparisonRow] = []

    try:
        with run_cm as platform_ctx:
            for runner_name in canonical_runners:
                driver = get_driver(runner_name)
                chosen_model = (
                    model_override
                    or (
                        resolved_settings.muse_model
                        if runner_name == "muse_api" and resolved_settings.muse_model
                        else None
                    )
                    or driver.default_model
                )
                unavailable_reason: str | None = None
                if runner_name == "codex_cli" and not offline:
                    unavailable_reason = "Codex unavailable: MCP-only isolation is unavailable"
                    client_version = "unavailable"
                elif offline:
                    client_version = f"offline-{driver.runner_name}"
                else:
                    try:
                        client_version = driver.probe_version(resolved_settings)
                    except (HarnessPreflightError, OSError) as exc:
                        # Only this runner is marked unavailable; the other runners still run.
                        unavailable_reason = scrub_for_log(
                            f"{type(exc).__name__}: {exc}", resolved_settings
                        )
                        client_version = "unavailable"

                for repeat_idx in range(1, repeats + 1):
                    started_at = datetime.now(UTC)
                    wall_start = time.monotonic()
                    config_hash = compute_config_hash(
                        golden_set_id=loaded.manifest.golden_set_id,
                        runner_name=driver.runner_name,
                        model_id=chosen_model,
                        doc_ids=[d.doc_id for d in docs],
                        max_refusals=resolved_settings.max_refusals,
                        max_turns=resolved_settings.max_turns,
                        repeat_index=repeat_idx,
                        offline=offline,
                        client_version=client_version,
                        scoring_inputs=json.dumps(
                            [d.model_dump(mode="json") for d in docs], sort_keys=True
                        ),
                    )
                    run_key = compute_run_key(
                        loaded.manifest.golden_set_id,
                        driver.runner_name,
                        chosen_model,
                        config_hash,
                    )
                    candidate_run_id = uuid4()

                    if use_db:
                        bench_run_id, db_started_at = upsert_bench_run(
                            run_id=candidate_run_id,
                            run_key=run_key,
                            golden_set_id=loaded.manifest.golden_set_id,
                            runner_name=driver.runner_name,
                            client_version=client_version,
                            model_id=chosen_model,
                            billing_mode=driver.billing_mode,
                            config_hash=config_hash,
                            started_at=started_at,
                            settings=resolved_settings,
                        )
                    else:
                        bench_run_id = candidate_run_id
                        db_started_at = started_at

                    finished_normally = False
                    try:
                        already_verified = (
                            load_verified_doc_scores(
                                bench_run_id,
                                loaded,
                                resolved_settings,
                            )
                            if use_db
                            else {}
                        )

                        doc_scores: list[DocScore] = []
                        for doc in docs:
                            existing_score = already_verified.get(doc.doc_id)
                            if existing_score is not None:
                                _logger.info(
                                    "bench_doc_skipped_verified",
                                    run_id=str(bench_run_id),
                                    runner=driver.runner_name,
                                    doc_id=doc.doc_id,
                                )
                                doc_scores.append(existing_score)
                                continue

                            exec_result: DriverExecutionResult
                            if unavailable_reason is not None:
                                exec_result = DriverExecutionResult(
                                    status="error",
                                    client_version="unavailable",
                                    model_id="unknown",
                                    billing_mode=driver.billing_mode,
                                    latency_ms=0,
                                    error_detail=unavailable_reason,
                                )
                            else:
                                try:
                                    exec_result = driver.execute_doc(
                                        loaded,
                                        doc,
                                        resolved_settings,
                                        chosen_model,
                                        offline,
                                        bench_run_id,
                                    )
                                except DOC_EXECUTION_ERRORS as exc:
                                    # One document's failure is recorded as its error; the
                                    # remaining documents and runners still execute.
                                    _logger.warning(
                                        "bench_doc_execution_failed",
                                        run_id=str(bench_run_id),
                                        runner=driver.runner_name,
                                        doc_id=doc.doc_id,
                                        error_type=type(exc).__name__,
                                        exc_info=True,
                                    )
                                    exec_result = doc_error_result(
                                        exc,
                                        resolved_settings,
                                        billing_mode=driver.billing_mode,
                                        client_version=client_version,
                                    )
                            scored = score_document(doc, exec_result)
                            scored.requested_model_id = chosen_model
                            doc_scores.append(scored)
                            if use_db:
                                save_doc_result(bench_run_id, scored, resolved_settings)

                        finished_at = datetime.now(UTC)
                        wall_time_s = max(0.0, time.monotonic() - wall_start)
                        final_status = derive_run_status(doc_scores)
                        resolved_models = sorted({d.model_id for d in doc_scores if d.model_id})
                        reported_model = (
                            ", ".join(resolved_models) if resolved_models else "unknown"
                        )
                        if use_db:
                            finish_bench_run(
                                bench_run_id,
                                final_status,
                                finished_at,
                                resolved_settings,
                                model_id=reported_model,
                            )
                        finished_normally = True
                    finally:
                        if use_db and not finished_normally:
                            with contextlib.suppress(psycopg.Error):
                                finish_bench_run(
                                    bench_run_id,
                                    "failed",
                                    datetime.now(UTC),
                                    resolved_settings,
                                )

                    runner_rows.append(
                        build_runner_summary(
                            run_id=bench_run_id,
                            run_key=run_key,
                            golden_set_id=loaded.manifest.golden_set_id,
                            runner_name=driver.runner_name,
                            client_version=client_version,
                            model_id=reported_model,
                            requested_model_id=chosen_model,
                            billing_mode=driver.billing_mode,
                            config_hash=config_hash,
                            started_at=db_started_at,
                            finished_at=finished_at,
                            doc_scores=doc_scores,
                            total_wall_time_s=wall_time_s,
                            status_override=final_status,
                        )
                    )

            if platform_ctx is not None:
                platform_ctx.set_metric("runners_count", len(runner_rows))
                platform_ctx.set_metric("docs_per_run", len(docs))
                all_failed = not runner_rows or all(row.status == "failed" for row in runner_rows)
                has_partial_or_failed = any(
                    row.status in ("partial", "failed") for row in runner_rows
                )
                if all_failed:
                    raise _RunFailedSignal("All benchmark runners finished with status='failed'")
                if has_partial_or_failed:
                    platform_ctx.mark_partial()
    except _RunFailedSignal:
        pass

    summary = BenchmarkSummary(
        golden_set_id=loaded.manifest.golden_set_id,
        generated_at=datetime.now(UTC),
        runners=runner_rows,
    )
    write_benchmark_artifacts(summary, resolved_output_dir)
    return summary
