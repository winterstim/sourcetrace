import json
from datetime import UTC, datetime
from pathlib import Path
from uuid import uuid4

import pytest

from mcp_bench.cli_runners import parse_claude_output, parse_gemini_output
from mcp_bench.manifest import ManifestError, load_manifest
from mcp_bench.models import DocSessionSnapshot, DriverExecutionResult, ManifestDocument
from mcp_bench.runner import compute_config_hash
from mcp_bench.scorer import build_runner_summary, score_document
from mcp_bench.store import _parse_extracted_payload, _row_to_doc_score


def test_client_version_changes_run_identity() -> None:
    args = dict(
        golden_set_id="v",
        runner_name="r",
        model_id="m",
        doc_ids=["a"],
        max_refusals=3,
        max_turns=10,
    )
    assert compute_config_hash(**args, client_version="1") != compute_config_hash(
        **args, client_version="2"
    )


def test_document_hash_checked_before_use(tmp_path: Path, golden_manifest_path: Path) -> None:
    original = json.loads(golden_manifest_path.read_text())
    doc = original["documents"][0]
    (tmp_path / "source.pdf").write_bytes(b"tampered")
    doc["file_path"] = "source.pdf"
    doc["ground_truth_path"] = None
    (tmp_path / "manifest.json").write_text(json.dumps({"documents": [doc]}))
    with pytest.raises(ManifestError, match="SHA-256"):
        load_manifest(tmp_path / "manifest.json")


def test_citation_micro_average_and_persisted_counts() -> None:
    doc = ManifestDocument(
        doc_id="a" * 64,
        doc_type="test",
        mime_type="application/pdf",
        file_path="a.pdf",
        page_count=1,
    )

    def make(submitted: int, verified: int):
        return score_document(
            doc,
            DriverExecutionResult(
                status="verified",
                client_version="1",
                model_id="resolved",
                billing_mode="subscription",
                latency_ms=1,
                session=DocSessionSnapshot(
                    doc_id=doc.doc_id,
                    attempts=1,
                    refusal_count=0,
                    total_submitted_candidates=submitted,
                    total_verified_candidates=verified,
                ),
            ),
        )

    scores = [make(1, 1), make(9, 0)]
    payload = dict(
        doc_type="test",
        expected_field_count=0,
        matched_field_count=0,
        submitted_candidate_count=1,
        verified_candidate_count=1,
        model_id="resolved",
    )
    assert _parse_extracted_payload(payload).model_id == "resolved"
    restored = _row_to_doc_score(
        (uuid4(), doc.doc_id, "verified", 1, 0, 1, 1, 0, 1, 0, 0, 0, payload, None),
        events=[],
    )
    assert restored.submitted_candidate_count == restored.verified_candidate_count == 1
    now = datetime.now(UTC)
    result = build_runner_summary(
        run_id=uuid4(),
        run_key="k",
        golden_set_id="v",
        runner_name="r",
        client_version="1",
        model_id="resolved",
        billing_mode="subscription",
        config_hash="h",
        started_at=now,
        finished_at=now,
        doc_scores=scores,
        total_wall_time_s=0,
    )
    assert result.verified_citation_rate == 0.1


def test_multiple_cli_models_reported_and_counted() -> None:
    claude = parse_claude_output(json.dumps({"modelUsage": {"b": {}, "a": {}}, "result": "ok"}), 0)
    assert claude.model_id == "a, b"
    gemini = parse_gemini_output(
        json.dumps(
            {
                "response": "ok",
                "stats": {
                    "models": {
                        "b": {"tokens": {"input": 2, "output": 3}},
                        "a": {"tokens": {"input": 5, "output": 7}},
                    }
                },
            }
        ),
        0,
    )
    assert gemini.model_id == "a, b"
    assert (gemini.input_tokens, gemini.output_tokens) == (7, 10)


def test_concurrent_submissions_respect_refusal_limit(golden_manifest_path: Path) -> None:
    import asyncio

    from mcp_bench.server import BenchSession, handle_submit_extraction

    loaded = load_manifest(golden_manifest_path)
    doc = loaded.manifest.documents[0]
    session = BenchSession(loaded_manifest=loaded, max_refusals=1)

    async def submit_concurrently():
        return await asyncio.gather(
            handle_submit_extraction(session, doc.doc_id, []),
            handle_submit_extraction(session, doc.doc_id, []),
            handle_submit_extraction(session, doc.doc_id, []),
        )

    results = asyncio.run(submit_concurrently())
    assert [r.status for r in results] == [
        "refused",
        "refused_limit_reached",
        "refused_limit_reached",
    ]
    assert session.get_snapshot(doc.doc_id).attempts == 2
    assert session.get_snapshot(doc.doc_id).refusal_count == 2


def test_live_codex_is_disabled(golden_manifest_path: Path, tmp_path: Path) -> None:
    from mcp_bench.cli_runners import HarnessPreflightError, execute_codex_doc
    from mcp_bench.config import MCPBenchSettings

    loaded = load_manifest(golden_manifest_path)
    with pytest.raises(HarnessPreflightError, match="MCP-only isolation"):
        execute_codex_doc(
            loaded, loaded.manifest.documents[0], MCPBenchSettings(data_dir=tmp_path), None, False
        )


def test_equal_value_at_unrelated_position_does_not_match() -> None:
    from core_verify.models import VerifiedField
    from mcp_bench.models import ExpectedFieldSpec

    doc = ManifestDocument(
        doc_id="a" * 64,
        doc_type="test",
        mime_type="application/pdf",
        file_path="a",
        page_count=1,
        expected_fields={
            "name": ExpectedFieldSpec(
                value="same", value_type="string", page_num=1, bbox_norm=(0.1, 0.1, 0.2, 0.2)
            )
        },
    )
    field = VerifiedField(
        field_path="name",
        value_raw="same",
        value_normalized="same",
        value_type="string",
        page_num=1,
        token_ids=["p1_t0001"],
        bbox_norm=(0.5, 0.5, 0.6, 0.6),
        source_quote="same",
        match_method="exact",
        match_score=100.0,
    )
    session = DocSessionSnapshot(
        doc_id=doc.doc_id,
        attempts=1,
        refusal_count=0,
        total_submitted_candidates=1,
        total_verified_candidates=1,
        verified_fields=[field],
    )
    result = score_document(
        doc,
        DriverExecutionResult(
            status="verified",
            client_version="1",
            model_id="model",
            billing_mode="subscription",
            latency_ms=1,
            session=session,
        ),
    )
    assert result.accuracy_score == 0
    assert result.field_scores[0].value_matched and not result.field_scores[0].matched
    session.verified_fields[0].bbox_norm = (0.0, 0.0, 1.0, 1.0)
    oversized = score_document(
        doc,
        DriverExecutionResult(
            status="verified",
            client_version="1",
            model_id="model",
            billing_mode="subscription",
            latency_ms=1,
            session=session,
        ),
    )
    assert oversized.field_scores[0].iou < 0.1
    assert oversized.matched_field_count == 0


def test_verified_snapshot_is_used_after_source_replacement(tmp_path: Path) -> None:
    import asyncio
    import hashlib

    from mcp_bench.server import BenchSession, handle_get_page

    content = b"<html><body>Verified original text</body></html>"
    doc_id = hashlib.sha256(content).hexdigest()
    source = tmp_path / "source.html"
    source.write_bytes(content)
    manifest = tmp_path / "manifest.json"
    manifest.write_text(
        json.dumps(
            {
                "documents": [
                    {
                        "doc_id": doc_id,
                        "doc_type": "test",
                        "mime_type": "text/html",
                        "file_path": "source.html",
                        "page_count": 1,
                    }
                ]
            }
        )
    )
    loaded = load_manifest(manifest)
    source.unlink()
    source.symlink_to(tmp_path / "replacement.html")
    (tmp_path / "replacement.html").write_text("<html><body>Untrusted replacement</body></html>")
    page = asyncio.run(
        handle_get_page(
            BenchSession(loaded_manifest=loaded, cache_dir=tmp_path / "cache"), doc_id, 1
        )
    )
    assert [token.text for token in page.tokens] == ["Verified", "original", "text"]
    assert "Untrusted" not in page.text
    with pytest.raises(ManifestError):
        load_manifest(manifest)


def test_codex_alias_cannot_bypass_live_block(golden_manifest_path: Path, tmp_path: Path) -> None:
    from mcp_bench.cli_runners import HarnessPreflightError, execute_codex_doc
    from mcp_bench.config import MCPBenchSettings

    loaded = load_manifest(golden_manifest_path)
    with pytest.raises(HarnessPreflightError, match="MCP-only isolation"):
        execute_codex_doc(
            loaded,
            loaded.manifest.documents[0],
            MCPBenchSettings(data_dir=tmp_path),
            None,
            False,
            runner_name="custom_alias",
        )


def test_legacy_citation_rate_is_unavailable_without_blocking_report() -> None:
    from mcp_bench.models import BenchmarkSummary, DocScore
    from mcp_bench.scorer import render_comparison_markdown

    legacy = DocScore(
        doc_id="a" * 64,
        doc_type="test",
        status="verified",
        attempts=1,
        refusal_count=0,
        expected_field_count=1,
        matched_field_count=1,
        accuracy_score=1,
        verified_citation_rate=1,
        mean_iou=1,
        latency_ms=1,
        input_tokens=0,
        output_tokens=0,
        tool_call_count=0,
    )
    now = datetime.now(UTC)
    row = build_runner_summary(
        run_id=uuid4(),
        run_key="k",
        golden_set_id="v",
        runner_name="r",
        client_version="1",
        model_id="unknown",
        billing_mode="subscription",
        config_hash="h",
        started_at=now,
        finished_at=now,
        doc_scores=[legacy],
        total_wall_time_s=0,
    )
    assert row.verified_citation_rate is None
    assert "unavailable" in render_comparison_markdown(
        BenchmarkSummary(golden_set_id="v", generated_at=now, runners=[row])
    )


def test_scoring_inputs_affect_run_identity() -> None:
    args = dict(
        golden_set_id="v",
        runner_name="r",
        model_id="m",
        doc_ids=["a"],
        max_refusals=3,
        max_turns=10,
    )
    assert compute_config_hash(**args, scoring_inputs="truth one") != compute_config_hash(
        **args, scoring_inputs="truth two"
    )


def test_manifest_limits_document_count_and_total_bytes(
    golden_manifest_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import mcp_bench.manifest as manifest_module

    monkeypatch.setattr(manifest_module, "MAX_MANIFEST_DOCUMENTS", 1)
    with pytest.raises(ManifestError, match="count exceeds"):
        load_manifest(golden_manifest_path)
    monkeypatch.setattr(manifest_module, "MAX_MANIFEST_DOCUMENTS", 100)
    original = load_manifest(golden_manifest_path)
    first_two = original.manifest.documents[:2]
    total = sum(len(original.doc_bytes[doc.doc_id]) for doc in first_two)
    monkeypatch.setattr(manifest_module, "MAX_MANIFEST_SOURCE_BYTES", total - 1)
    with pytest.raises(ManifestError, match="size limit"):
        load_manifest(golden_manifest_path)
    monkeypatch.setattr(manifest_module, "MAX_MANIFEST_SOURCE_BYTES", 1)
    with pytest.raises(ManifestError, match="size limit"):
        load_manifest(golden_manifest_path)


def test_child_manifest_freezes_parent_sources_and_truth(
    golden_manifest_path: Path, tmp_path: Path
) -> None:
    from mcp_bench.cli_runners import _write_frozen_manifest

    loaded = load_manifest(golden_manifest_path)
    doc = loaded.manifest.documents[0]
    path = _write_frozen_manifest(loaded, doc, tmp_path)
    frozen = load_manifest(path)
    assert frozen.doc_bytes[doc.doc_id] == loaded.doc_bytes[doc.doc_id]
    assert frozen.docs_by_id[doc.doc_id].expected_fields == doc.expected_fields
    assert frozen.docs_by_id[doc.doc_id].locale_hint == doc.locale_hint
    assert frozen.docs_by_id[doc.doc_id].ground_truth_path is None


def test_unavailable_codex_does_not_stop_other_runners(
    golden_manifest_path: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import mcp_bench.runner as runner_module
    from mcp_bench.config import MCPBenchSettings
    from mcp_bench.harness import RunnerDriverSpec

    def no_call(*args):
        raise AssertionError("Codex must not be called or probed")

    codex = RunnerDriverSpec(
        runner_name="codex_cli",
        billing_mode="subscription",
        default_model="requested",
        probe_version=no_call,
        execute_doc=no_call,
    )

    def run_ok(loaded, doc, settings, model, offline, run_id):
        return DriverExecutionResult(
            status="verified",
            client_version="test",
            model_id="model",
            billing_mode="subscription",
            latency_ms=1,
        )

    supported = RunnerDriverSpec(
        runner_name="claude_cli",
        billing_mode="subscription",
        default_model="model",
        probe_version=lambda _: "test",
        execute_doc=run_ok,
    )
    monkeypatch.setattr(
        runner_module, "get_driver", lambda name: codex if name == "codex_cli" else supported
    )
    loaded = load_manifest(golden_manifest_path)
    summary = runner_module.run_benchmark(
        golden_manifest_path,
        runners=["codex_cli", "claude_cli"],
        doc_ids=[loaded.manifest.documents[0].doc_id],
        persist_db=False,
        output_dir=tmp_path,
        settings=MCPBenchSettings(data_dir=tmp_path),
    )
    assert [row.status for row in summary.runners] == ["failed", "completed"]
    assert summary.runners[0].client_version == "unavailable"
    assert "MCP-only isolation" in summary.runners[0].doc_scores[0].error_detail
    assert (tmp_path / "benchmark_summary.json").is_file()
    assert "unavailable" in (tmp_path / "benchmark_comparison.md").read_text()


def test_per_document_execution_failures_do_not_abort_run(
    golden_manifest_path: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import mcp_bench.runner as runner_module
    from mcp_bench.cli_runners import HarnessPreflightError
    from mcp_bench.config import MCPBenchSettings
    from mcp_bench.harness import RunnerDriverSpec

    loaded = load_manifest(golden_manifest_path)
    doc_ids = [doc.doc_id for doc in loaded.manifest.documents[:3]]
    calls: list[str] = []

    def flaky_execute(loaded_m, doc, settings, model, offline, run_id):
        calls.append(doc.doc_id)
        if doc.doc_id == doc_ids[0]:
            raise HarnessPreflightError("claude vanished after preflight")
        if doc.doc_id == doc_ids[1]:
            raise OSError("exec failed: no such file or directory")
        return DriverExecutionResult(
            status="verified",
            client_version="test",
            model_id="model",
            billing_mode="subscription",
            latency_ms=1,
        )

    driver = RunnerDriverSpec(
        runner_name="claude_cli",
        billing_mode="subscription",
        default_model="model",
        probe_version=lambda _: "test",
        execute_doc=flaky_execute,
    )
    monkeypatch.setattr(runner_module, "get_driver", lambda _name: driver)
    summary = runner_module.run_benchmark(
        golden_manifest_path,
        runners=["claude_cli"],
        doc_ids=doc_ids,
        persist_db=False,
        output_dir=tmp_path,
        settings=MCPBenchSettings(data_dir=tmp_path),
    )
    assert calls == doc_ids
    row = summary.runners[0]
    assert [score.status for score in row.doc_scores] == ["error", "error", "verified"]
    assert "HarnessPreflightError" in (row.doc_scores[0].error_detail or "")
    assert "OSError" in (row.doc_scores[1].error_detail or "")
    assert (tmp_path / "benchmark_summary.json").is_file()
    assert (tmp_path / "benchmark_comparison.md").is_file()


def test_probe_os_error_marks_only_that_runner_unavailable(
    golden_manifest_path: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import mcp_bench.runner as runner_module
    from mcp_bench.config import MCPBenchSettings
    from mcp_bench.harness import RunnerDriverSpec

    def _permission_denied(_settings: object) -> str:
        raise PermissionError(13, "Permission denied", "/opt/gemini")

    def _must_not_run(*_args: object) -> DriverExecutionResult:
        raise AssertionError("runner with a failed probe must not execute documents")

    def _ok(*_args: object) -> DriverExecutionResult:
        return DriverExecutionResult(
            status="verified",
            client_version="test",
            model_id="model",
            billing_mode="subscription",
            latency_ms=1,
        )

    broken = RunnerDriverSpec(
        runner_name="gemini_cli",
        billing_mode="subscription",
        default_model="model",
        probe_version=_permission_denied,
        execute_doc=_must_not_run,
    )
    working = RunnerDriverSpec(
        runner_name="claude_cli",
        billing_mode="subscription",
        default_model="model",
        probe_version=lambda _: "test",
        execute_doc=_ok,
    )
    specs = {"gemini_cli": broken, "claude_cli": working}
    monkeypatch.setattr(runner_module, "get_driver", lambda name: specs[name])
    loaded = load_manifest(golden_manifest_path)
    summary = runner_module.run_benchmark(
        golden_manifest_path,
        runners=["gemini_cli", "claude_cli"],
        doc_ids=[loaded.manifest.documents[0].doc_id],
        persist_db=False,
        output_dir=tmp_path,
        settings=MCPBenchSettings(data_dir=tmp_path),
    )
    assert [row.status for row in summary.runners] == ["failed", "completed"]
    assert summary.runners[0].client_version == "unavailable"
    assert "PermissionError" in (summary.runners[0].doc_scores[0].error_detail or "")
    assert (tmp_path / "benchmark_summary.json").is_file()


def test_driver_bug_exception_still_propagates(
    golden_manifest_path: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import mcp_bench.runner as runner_module
    from mcp_bench.config import MCPBenchSettings
    from mcp_bench.harness import RunnerDriverSpec

    def _buggy(*_args: object) -> DriverExecutionResult:
        raise ValueError("converter received unexpected candidate shape")

    driver = RunnerDriverSpec(
        runner_name="claude_cli",
        billing_mode="subscription",
        default_model="model",
        probe_version=lambda _: "test",
        execute_doc=_buggy,
    )
    monkeypatch.setattr(runner_module, "get_driver", lambda _name: driver)
    loaded = load_manifest(golden_manifest_path)
    with pytest.raises(ValueError, match="unexpected candidate shape"):
        runner_module.run_benchmark(
            golden_manifest_path,
            runners=["claude_cli"],
            doc_ids=[loaded.manifest.documents[0].doc_id],
            persist_db=False,
            output_dir=tmp_path,
            settings=MCPBenchSettings(data_dir=tmp_path),
        )


def test_offline_execution_reports_no_actual_model(
    golden_manifest_path: Path, tmp_path: Path
) -> None:
    from mcp_bench.config import MCPBenchSettings
    from mcp_bench.runner import run_benchmark

    loaded = load_manifest(golden_manifest_path)
    summary = run_benchmark(
        golden_manifest_path,
        runners=["claude_cli"],
        doc_ids=[loaded.manifest.documents[0].doc_id],
        model_override="requested",
        offline=True,
        persist_db=False,
        output_dir=tmp_path,
        settings=MCPBenchSettings(data_dir=tmp_path),
    )
    row = summary.runners[0]
    assert row.model_id == "unknown"
    assert row.requested_model_id == "requested"
    assert row.doc_scores[0].model_id == "unknown"
    assert row.doc_scores[0].requested_model_id == "requested"


def test_all_failed_cli_returns_nonzero_and_preserves_artifacts(
    golden_manifest_path: Path, tmp_path: Path
) -> None:
    from mcp_bench.__main__ import main

    code = main(
        [
            "run",
            "--manifest",
            str(golden_manifest_path),
            "--runners",
            "codex_cli",
            "--no-db",
            "--output-dir",
            str(tmp_path),
        ]
    )
    assert code == 1
    assert (tmp_path / "benchmark_summary.json").is_file()
    assert (tmp_path / "benchmark_comparison.md").is_file()


def test_persisted_counts_take_precedence_over_saved_field_scores() -> None:
    from decimal import Decimal

    from mcp_bench.store import _row_to_doc_score

    score = {
        "field_path": "field",
        "expected_value": "value",
        "submitted_value": "value",
        "value_matched": True,
        "page_matched": True,
        "matched": True,
        "iou": 1.0,
        "verified": True,
    }
    row = (
        None,
        "a" * 64,
        "verified",
        1,
        0,
        Decimal("0.5"),
        Decimal("1"),
        Decimal("1"),
        1,
        1,
        1,
        Decimal("0"),
        {
            "doc_type": "original",
            "expected_field_count": 2,
            "matched_field_count": 1,
            "field_scores": [score],
        },
        None,
    )
    result = _row_to_doc_score(row, events=[])
    assert (result.expected_field_count, result.matched_field_count) == (2, 1)
    assert result.doc_type == "original"
    incomplete = (*row[:12], {"doc_type": "original"}, row[-1])
    with pytest.raises(ValueError, match="lacks valid field counts"):
        _row_to_doc_score(incomplete, events=[])
