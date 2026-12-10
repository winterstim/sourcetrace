import json
from pathlib import Path
from uuid import UUID

import pytest

from mcp_bench import harness as harness_mod
from mcp_bench.__main__ import main as cli_main
from mcp_bench.config import MCPBenchSettings
from mcp_bench.harness import RunnerDriverSpec, register_driver
from mcp_bench.manifest import load_manifest
from mcp_bench.models import BenchmarkSummary, DocSessionSnapshot, DriverExecutionResult
from mcp_bench.runner import run_benchmark
from mcp_bench.store import load_benchmark_summary
from sourcetrace_platform.db import get_connection


def test_offline_benchmark_persists_to_postgres_and_writes_artifacts(
    clean_mcp_bench_db: MCPBenchSettings,
    golden_manifest_path: Path,
) -> None:
    loaded = load_manifest(golden_manifest_path)
    two_docs = [loaded.manifest.documents[0].doc_id, loaded.manifest.documents[-1].doc_id]

    summary = run_benchmark(
        golden_manifest_path,
        runners=("claude", "codex"),
        doc_ids=two_docs,
        offline=True,
        persist_db=True,
        settings=clean_mcp_bench_db,
    )
    assert len(summary.runners) == 2
    for row in summary.runners:
        assert row.billing_mode == "subscription"
        assert row.total_cost_usd == 0
        assert row.total_docs == 2
        assert row.verified_docs == 2
        assert row.accuracy == 1.0
        assert row.verified_citation_rate == 1.0
        assert row.mean_iou > 0.5

    assert (clean_mcp_bench_db.artifacts_dir / "benchmark_summary.json").is_file()
    assert (clean_mcp_bench_db.artifacts_dir / "benchmark_comparison.md").is_file()

    with get_connection("mcp_bench", settings=clean_mcp_bench_db) as conn:
        runs_cnt = conn.execute("SELECT COUNT(*) FROM mcp_bench.bench_runs").fetchone()
        docs_cnt = conn.execute("SELECT COUNT(*) FROM mcp_bench.doc_results").fetchone()
        events_cnt = conn.execute("SELECT COUNT(*) FROM mcp_bench.tool_events").fetchone()
        assert runs_cnt is not None and runs_cnt[0] == 2
        assert docs_cnt is not None and docs_cnt[0] == 4
        assert events_cnt is not None and events_cnt[0] >= 8

    reloaded = load_benchmark_summary(clean_mcp_bench_db, loaded_manifest=loaded)
    assert len(reloaded.runners) == 2
    assert {r.runner_name for r in reloaded.runners} == {"claude_cli", "codex_cli"}

    # A later manifest can describe different truth for the same source document.
    # Existing reports must continue to use the counts and type persisted at scoring time.
    for doc_id in two_docs:
        doc = loaded.docs_by_id[doc_id]
        loaded.docs_by_id[doc_id] = doc.model_copy(
            update={"expected_fields": {}, "doc_type": "changed_type"}
        )
    changed_manifest_summary = load_benchmark_summary(clean_mcp_bench_db, loaded_manifest=loaded)
    assert [r.accuracy for r in changed_manifest_summary.runners] == [1.0, 1.0]
    for original, after in zip(reloaded.runners, changed_manifest_summary.runners, strict=True):
        assert [d.expected_field_count for d in after.doc_scores] == [
            d.expected_field_count for d in original.doc_scores
        ]
        assert [d.matched_field_count for d in after.doc_scores] == [
            d.matched_field_count for d in original.doc_scores
        ]
        assert [d.doc_type for d in after.doc_scores] == [d.doc_type for d in original.doc_scores]

    # Legacy rows with absent or invalid explicit counts fall back to their own field scores.
    with get_connection("mcp_bench", settings=clean_mcp_bench_db) as conn, conn.transaction():
        conn.execute(
            """UPDATE mcp_bench.doc_results SET extracted_json =
               extracted_json || '{"expected_field_count": 0, "matched_field_count": 99}'::jsonb"""
        )
    legacy = load_benchmark_summary(clean_mcp_bench_db, loaded_manifest=loaded)
    assert [r.accuracy for r in legacy.runners] == [1.0, 1.0]
    for original, after in zip(reloaded.runners, legacy.runners, strict=True):
        assert [d.expected_field_count for d in after.doc_scores] == [
            d.expected_field_count for d in original.doc_scores
        ]
        assert [d.matched_field_count for d in after.doc_scores] == [
            d.matched_field_count for d in original.doc_scores
        ]


def test_rerun_idempotency_skips_verified_and_replaces_failed_docs(
    clean_mcp_bench_db: MCPBenchSettings,
    golden_manifest_path: Path,
) -> None:
    loaded = load_manifest(golden_manifest_path)
    doc_a = loaded.manifest.documents[0]
    doc_b = loaded.manifest.documents[1]
    calls: list[str] = []

    def _flaky_execute(
        _manifest: object,
        doc: object,
        _settings: MCPBenchSettings,
        _model: str | None,
        _offline: bool,
        _run_id: UUID,
    ) -> DriverExecutionResult:
        assert hasattr(doc, "doc_id")
        calls.append(doc.doc_id)
        if doc.doc_id == doc_b.doc_id and calls.count(doc_b.doc_id) == 1:
            return DriverExecutionResult(
                status="error",
                client_version="flaky-1.0",
                model_id="flaky-m1",
                billing_mode="subscription",
                latency_ms=10,
                session=DocSessionSnapshot(
                    doc_id=doc.doc_id,
                    status="pending",
                    attempts=1,
                    refusal_count=0,
                    total_submitted_candidates=0,
                    total_verified_candidates=0,
                ),
                error_detail="transient failure",
            )
        return DriverExecutionResult(
            status="verified",
            client_version="flaky-1.0",
            model_id="flaky-m1",
            billing_mode="subscription",
            latency_ms=15,
            session=DocSessionSnapshot(
                doc_id=doc.doc_id,
                status="verified",
                attempts=1,
                refusal_count=0,
                total_submitted_candidates=1,
                total_verified_candidates=1,
            ),
        )

    prev_registry = dict(harness_mod._DRIVER_REGISTRY)
    prev_aliases = dict(harness_mod._RUNNER_ALIASES)
    try:
        register_driver(
            RunnerDriverSpec(
                runner_name="idempotency_test_runner",
                billing_mode="subscription",
                default_model="flaky-m1",
                probe_version=lambda _s: "flaky-1.0",
                execute_doc=_flaky_execute,
            )
        )

        first = run_benchmark(
            golden_manifest_path,
            runners=("idempotency_test_runner",),
            doc_ids=(doc_a.doc_id, doc_b.doc_id),
            persist_db=True,
            settings=clean_mcp_bench_db,
        )
        assert first.runners[0].status == "partial"
        assert first.runners[0].verified_docs == 1
        assert first.runners[0].error_docs == 1

        second = run_benchmark(
            golden_manifest_path,
            runners=("idempotency_test_runner",),
            doc_ids=(doc_a.doc_id, doc_b.doc_id),
            persist_db=True,
            settings=clean_mcp_bench_db,
        )
        assert second.runners[0].run_id == first.runners[0].run_id
        assert second.runners[0].started_at == first.runners[0].started_at
        assert second.runners[0].status == "completed"
        assert second.runners[0].verified_docs == 2
        assert calls.count(doc_a.doc_id) == 1
        assert calls.count(doc_b.doc_id) == 2
    finally:
        harness_mod._DRIVER_REGISTRY.clear()
        harness_mod._DRIVER_REGISTRY.update(prev_registry)
        harness_mod._RUNNER_ALIASES.clear()
        harness_mod._RUNNER_ALIASES.update(prev_aliases)


def test_cli_run_offline_no_db_report_and_score(
    golden_manifest_path: Path,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.delenv("DATABASE_URL", raising=False)
    loaded = load_manifest(golden_manifest_path)
    doc_id = loaded.manifest.documents[0].doc_id
    out_dir = tmp_path / "cli_artifacts"

    rc = cli_main(
        [
            "run",
            "--manifest",
            str(golden_manifest_path),
            "--runners",
            "claude",
            "--doc-ids",
            doc_id,
            "--offline",
            "--no-db",
            "--output-dir",
            str(out_dir),
        ]
    )
    assert rc == 0
    captured = capsys.readouterr().out
    summary = BenchmarkSummary.model_validate_json(captured)
    assert summary.runners[0].verified_docs == 1

    submissions_path = tmp_path / "submissions.json"
    submissions_path.write_text(
        json.dumps(
            {
                doc_id: [
                    vf.model_dump(mode="json")
                    for vf in summary.runners[0].doc_scores[0].verified_fields
                ]
            }
        ),
        encoding="utf-8",
    )
    score_out = tmp_path / "score_report.json"
    rc_score = cli_main(
        [
            "score",
            "--manifest",
            str(golden_manifest_path),
            "--submissions",
            str(submissions_path),
            "--output",
            str(score_out),
        ]
    )
    assert rc_score == 0
    capsys.readouterr()
    assert score_out.is_file()

    rc_report = cli_main(
        [
            "report",
            "--summary",
            str(out_dir / "benchmark_summary.json"),
            "--output-dir",
            str(tmp_path / "re_rendered"),
        ]
    )
    assert rc_report == 0
    assert (tmp_path / "re_rendered" / "benchmark_comparison.md").is_file()


def test_offline_full_golden_manifest_all_ten_docs(
    golden_manifest_path: Path,
    tmp_path: Path,
) -> None:
    settings = MCPBenchSettings(
        env="ci",
        data_dir=tmp_path / "data",
        artifacts_dir=tmp_path / "artifacts",
    )
    summary = run_benchmark(
        golden_manifest_path,
        runners=("claude",),
        offline=True,
        persist_db=False,
        settings=settings,
    )
    row = summary.runners[0]
    assert row.total_docs == 10
    assert row.verified_docs >= 8
    assert row.accuracy >= 0.8
    assert row.mean_iou > 0.3
