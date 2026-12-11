import asyncio
import json
import os
import sys
import time
from decimal import Decimal
from pathlib import Path
from uuid import uuid4

import pytest

from llm_adapter.models import LLMResponse, TokenUsage
from mcp_bench import harness as harness_mod
from mcp_bench.config import MCPBenchSettings
from mcp_bench.harness import (
    MuseCandidateInput,
    MuseToolStep,
    SubprocessOutcome,
    _execute_cli_doc,
    _find_tokens_for_expected,
    build_isolated_env,
    get_driver,
    parse_claude_output,
    parse_codex_output,
    parse_gemini_output,
    run_isolated_subprocess,
)
from mcp_bench.manifest import load_manifest
from mcp_bench.models import DocSessionSnapshot, PageTokenOut
from mcp_bench.server import BenchSession, handle_get_page

_ALL_SENSITIVE_KEYS = (
    "OPENAI_API_KEY",
    "ANTHROPIC_API_KEY",
    "GEMINI_API_KEY",
    "GOOGLE_API_KEY",
    "CODEX_API_KEY",
    "MUSE_API_KEY",
    "MODEL_API_KEY",
    "DATABASE_URL",
    "ADMIN_DATABASE_URL",
    "COMPANIES_HOUSE_API_KEY",
    "AWS_SECRET_ACCESS_KEY",
    "GITHUB_TOKEN",
)


def test_build_isolated_env_strips_all_api_keys_and_non_allowlisted_vars(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    for key in _ALL_SENSITIVE_KEYS:
        monkeypatch.setenv(key, f"secret-{key}")
    monkeypatch.setenv("CUSTOM_INTERNAL_FLAG", "should-not-leak")

    isolated = build_isolated_env(
        extra_env={
            "CODEX_HOME": "/tmp/isolated_codex",
            "DATABASE_URL": "postgres://sneaky",
            "ADMIN_DATABASE_URL": "postgres://admin",
            "OPENAI_API_KEY": "sk-sneaky",
            "ANTHROPIC_API_KEY": "sk-ant-sneaky",
            "GEMINI_API_KEY": "AIza-sneaky",
            "GOOGLE_API_KEY": "AIza-google-sneaky",
            "CODEX_API_KEY": "codex-sneaky",
            "MUSE_API_KEY": "muse-sneaky",
            "MODEL_API_KEY": "model-sneaky",
        }
    )

    assert isolated["CODEX_HOME"] == "/tmp/isolated_codex"
    assert "CUSTOM_INTERNAL_FLAG" not in isolated
    for key in _ALL_SENSITIVE_KEYS:
        assert key not in isolated
    assert set(isolated).issubset(
        {"PATH", "HOME", "USER", "LANG", "LC_ALL", "TMPDIR", "CODEX_HOME"}
    )


def test_subprocess_cwd_env_isolation_and_process_group_kill(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("OPENAI_API_KEY", "sk-leak-check")
    monkeypatch.setenv("COMPANIES_HOUSE_API_KEY", "ch-leak-check")
    monkeypatch.setenv("DATABASE_URL", "postgres://user:pass@localhost:5432/db")

    work_dir = tmp_path / "isolated_cwd"
    work_dir.mkdir()

    # 1. Verify isolated cwd and stripped environment inside actual subprocess
    probe_script = (
        "import json, os; "
        "print(json.dumps({'cwd': os.getcwd(), 'keys': sorted(os.environ.keys())}))"
    )
    ok_outcome = run_isolated_subprocess(
        [sys.executable, "-c", probe_script],
        cwd=work_dir,
        env=build_isolated_env(),
        timeout_s=5.0,
    )
    assert not ok_outcome.timed_out
    assert ok_outcome.returncode == 0
    payload = json.loads(ok_outcome.stdout.strip())
    assert payload["cwd"] == str(work_dir.resolve())
    for key in ("OPENAI_API_KEY", "COMPANIES_HOUSE_API_KEY", "DATABASE_URL"):
        assert key not in payload["keys"]

    # 2. Verify process-group kill terminates a child AND its grandchild (even ignoring SIGTERM)
    pid_file = tmp_path / "grandchild.pid"
    child_cmd = "import signal, time; signal.signal(signal.SIGTERM, signal.SIG_IGN); time.sleep(30)"
    spawn_script = (
        "import os, signal, subprocess, sys, time\n"
        "signal.signal(signal.SIGTERM, signal.SIG_IGN)\n"
        f"p = subprocess.Popen([sys.executable, '-c', {child_cmd!r}])\n"
        f"tmp = {str(pid_file) + '.tmp'!r}\n"
        "open(tmp, 'w').write(str(p.pid))\n"
        f"os.replace(tmp, {str(pid_file)!r})\n"
        "time.sleep(30)\n"
    )
    timeout_outcome = run_isolated_subprocess(
        [sys.executable, "-c", spawn_script],
        cwd=work_dir,
        env=build_isolated_env(),
        # Long enough for two cold Python start-ups on a loaded machine; the sleeping script
        # never exits on its own, so the timeout is what ends it.
        timeout_s=3.0,
    )
    assert timeout_outcome.timed_out is True
    assert timeout_outcome.returncode is None
    # The pid file is renamed into place, so it is either absent or complete.
    assert pid_file.is_file(), "spawn script never recorded its grandchild"
    if pid_file.is_file():
        grandchild_pid = int(pid_file.read_text(encoding="utf-8").strip())
        # Give OS a tiny moment to reap the process group after SIGKILL
        deadline = time.monotonic() + 1.0
        alive = True
        while time.monotonic() < deadline:
            try:
                os.kill(grandchild_pid, 0)
                time.sleep(0.05)
            except ProcessLookupError:
                alive = False
                break
        assert not alive, f"Grandchild process {grandchild_pid} survived process-group kill"


def test_cli_output_parsers_malformed_json_and_metadata_edge_cases() -> None:
    # Claude: malformed JSON with exit 0 vs exit 1
    assert parse_claude_output("{broken json", 0).ok is True
    claude_fail = parse_claude_output("not json at all", 2)
    assert claude_fail.ok is False
    assert "code 2" in (claude_fail.error_detail or "")

    # Claude: JSON array + non-list mcp_server_errors
    claude_str_err = parse_claude_output(
        json.dumps([{"type": "init", "mcp_server_errors": "failed to start"}]),
        0,
    )
    assert claude_str_err.ok is False
    assert "mcp_server_errors" in (claude_str_err.error_detail or "")

    # Claude: fallback "model" field and boolean/negative token guards
    claude_meta = parse_claude_output(
        "\n".join(
            [
                "corrupt line {",
                json.dumps(
                    {
                        "type": "result",
                        "model": "claude-3-7-sonnet",
                        "result": "ok",
                        "usage": {"input_tokens": True, "output_tokens": -5},
                    }
                ),
            ]
        ),
        0,
    )
    assert claude_meta.ok is True
    assert claude_meta.model_id == "claude-3-7-sonnet"
    assert claude_meta.input_tokens == 0
    assert claude_meta.output_tokens == 0

    # Codex: malformed lines interleaved with valid JSONL and final_message fallback
    codex_mixed = parse_codex_output(
        "\n".join(
            [
                "WARN: noisy stderr/stdout line",
                "{bad jsonl",
                json.dumps({"model": "o4-mini", "final_message": "Done extracting"}),
                json.dumps({"usage": {"input_tokens": 310, "output_tokens": 55}}),
            ]
        ),
        0,
        None,
    )
    assert codex_mixed.ok is True
    assert codex_mixed.model_id == "o4-mini"
    assert codex_mixed.input_tokens == 310
    assert codex_mixed.output_tokens == 55
    assert codex_mixed.final_text == "Done extracting"

    verified_snap = DocSessionSnapshot(
        doc_id="a" * 64,
        status="verified",
        attempts=1,
        refusal_count=0,
        total_submitted_candidates=1,
        total_verified_candidates=1,
    )
    assert parse_codex_output("not json", 0, verified_snap).ok is False
    assert parse_codex_output(json.dumps({"final_message": "ok"}), 1, verified_snap).ok is False

    # Gemini: tokens.output fallback, malformed JSON, and exit codes 1, 42, 53
    gemini_out = parse_gemini_output(
        json.dumps(
            {
                "response": "extracted",
                "stats": {"models": {"gemini-2.5-flash": {"tokens": {"input": 140, "output": 33}}}},
            }
        ),
        0,
    )
    assert gemini_out.ok is True
    assert gemini_out.model_id == "gemini-2.5-flash"
    assert gemini_out.input_tokens == 140
    assert gemini_out.output_tokens == 33

    assert parse_gemini_output("not json", 0).ok is True
    assert parse_gemini_output("not json", 1).ok is False
    assert "42" in (parse_gemini_output("{bad", 42).error_detail or "")
    assert "53" in (parse_gemini_output("{bad", 53).error_detail or "")


def test_execute_cli_doc_handles_timeout_verified_and_refused_states(
    golden_manifest_path: Path,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    loaded = load_manifest(golden_manifest_path)
    doc = loaded.manifest.documents[0]
    settings = MCPBenchSettings(env="ci", data_dir=tmp_path / "data")
    monkeypatch.setattr(harness_mod, "probe_cli_version", lambda _b, _s: "codex-cli 0.172.0")

    # 1. Timeout maps to status="timeout" and zero subscription cost
    monkeypatch.setattr(
        harness_mod,
        "run_isolated_subprocess",
        lambda *_a, **_kw: SubprocessOutcome(
            returncode=None, stdout="", stderr="", timed_out=True, duration_ms=120000
        ),
    )
    timeout_res = _execute_cli_doc(
        runner_name="test_cli",
        binary_name="codex",
        default_model="o3",
        loaded_manifest=loaded,
        doc=doc,
        settings=settings,
        model=None,
        offline=False,
        build_cmd_fn=lambda _r, _w, _s, _p, _m: (["codex", "exec", "x"], {}),
        parse_fn=parse_codex_output,
    )
    assert timeout_res.status == "timeout"
    assert timeout_res.model_id == "unknown"
    assert timeout_res.cost_usd == Decimal("0.000000")
    assert timeout_res.billing_mode == "subscription"

    # 2. Session state file written with status="verified" -> status="verified"
    def _verified_subproc(
        _cmd: list[str],
        *,
        state_holder: list[Path],
        **_kw: object,
    ) -> SubprocessOutcome:
        snap = DocSessionSnapshot(
            doc_id=doc.doc_id,
            status="verified",
            attempts=1,
            refusal_count=0,
            total_submitted_candidates=1,
            total_verified_candidates=1,
        )
        state_holder[0].write_text(snap.model_dump_json(), encoding="utf-8")
        return SubprocessOutcome(
            returncode=0,
            stdout=json.dumps({"model": "o3-2025", "final_message": "done"}),
            stderr="",
            timed_out=False,
            duration_ms=450,
        )

    holder: list[Path] = []

    def _build_and_capture(
        _root: Path, _work: Path, state_file: Path, _prompt: str, _model: str | None
    ) -> tuple[list[str], dict[str, str]]:
        holder.clear()
        holder.append(state_file)
        return ["codex", "exec", "x"], {}

    monkeypatch.setattr(
        harness_mod,
        "run_isolated_subprocess",
        lambda cmd, **kw: _verified_subproc(cmd, state_holder=holder, **kw),
    )
    ok_res = _execute_cli_doc(
        runner_name="test_cli",
        binary_name="codex",
        default_model="o3",
        loaded_manifest=loaded,
        doc=doc,
        settings=settings,
        model=None,
        offline=False,
        build_cmd_fn=_build_and_capture,
        parse_fn=parse_codex_output,
    )
    assert ok_res.status == "verified"
    assert ok_res.model_id == "o3-2025"

    # 3. Session state file written with status="refused" -> status="refused"
    def _refused_subproc(
        _cmd: list[str],
        *,
        state_holder: list[Path],
        **_kw: object,
    ) -> SubprocessOutcome:
        snap = DocSessionSnapshot(
            doc_id=doc.doc_id,
            status="refused",
            attempts=4,
            refusal_count=4,
            total_submitted_candidates=4,
            total_verified_candidates=0,
        )
        state_holder[0].write_text(snap.model_dump_json(), encoding="utf-8")
        return SubprocessOutcome(
            returncode=0,
            stdout=json.dumps({"final_message": "refused"}),
            stderr="",
            timed_out=False,
            duration_ms=300,
        )

    monkeypatch.setattr(
        harness_mod,
        "run_isolated_subprocess",
        lambda cmd, **kw: _refused_subproc(cmd, state_holder=holder, **kw),
    )
    refused_res = _execute_cli_doc(
        runner_name="test_cli",
        binary_name="codex",
        default_model="o3",
        loaded_manifest=loaded,
        doc=doc,
        settings=settings,
        model=None,
        offline=False,
        build_cmd_fn=_build_and_capture,
        parse_fn=parse_codex_output,
    )
    assert refused_res.status == "refused"


def test_verified_session_with_nonzero_cli_exit_stays_verified(
    golden_manifest_path: Path,
    tmp_path: Path,
) -> None:
    loaded = load_manifest(golden_manifest_path)
    doc = loaded.manifest.documents[0]
    settings = MCPBenchSettings(env="ci", data_dir=tmp_path / "data")
    state_paths: list[Path] = []

    def _build(
        _root: Path, _work: Path, state_file: Path, _prompt: str, _model: str | None
    ) -> tuple[list[str], dict[str, str]]:
        state_paths.append(state_file)
        return ["claude", "-p", "x"], {}

    def _submitted_then_hit_max_turns(_cmd: list[str], **_kw: object) -> SubprocessOutcome:
        snap = DocSessionSnapshot(
            doc_id=doc.doc_id,
            status="verified",
            attempts=1,
            refusal_count=0,
            total_submitted_candidates=1,
            total_verified_candidates=1,
        )
        state_paths[0].write_text(snap.model_dump_json(), encoding="utf-8")
        return SubprocessOutcome(
            returncode=1,
            stdout=json.dumps({"model": "claude-sonnet-x", "result": "stopped"}),
            stderr="Reached maximum number of turns",
            timed_out=False,
            duration_ms=800,
        )

    res = _execute_cli_doc(
        runner_name="claude_cli",
        binary_name="claude",
        default_model="claude-sonnet",
        loaded_manifest=loaded,
        doc=doc,
        settings=settings,
        model=None,
        offline=False,
        build_cmd_fn=_build,
        parse_fn=lambda out, rc, _snap: parse_claude_output(out, rc),
        run_fn=_submitted_then_hit_max_turns,
    )
    assert res.status == "verified"
    assert res.session is not None
    assert res.session.status == "verified"
    assert res.error_detail is not None
    assert "exited with code 1" in res.error_detail
    assert "Reached maximum number of turns" in res.error_detail


def test_execute_cli_doc_converts_per_doc_exceptions_to_error_result(
    golden_manifest_path: Path,
    tmp_path: Path,
) -> None:
    loaded = load_manifest(golden_manifest_path)
    doc = loaded.manifest.documents[0]
    settings = MCPBenchSettings(env="ci", data_dir=tmp_path / "data")

    def _vanished(_cmd: list[str], **_kw: object) -> SubprocessOutcome:
        raise OSError("[Errno 2] No such file or directory: 'claude'")

    res = _execute_cli_doc(
        runner_name="claude_cli",
        binary_name="claude",
        default_model="claude-sonnet",
        loaded_manifest=loaded,
        doc=doc,
        settings=settings,
        model=None,
        offline=False,
        build_cmd_fn=lambda _r, _w, _s, _p, _m: (["claude", "-p", "x"], {}),
        parse_fn=lambda out, rc, _snap: parse_claude_output(out, rc),
        run_fn=_vanished,
    )
    assert res.status == "error"
    assert res.error_detail is not None
    assert res.error_detail.startswith("OSError:")
    assert res.billing_mode == "subscription"


def test_malformed_session_state_becomes_doc_error(
    golden_manifest_path: Path,
    tmp_path: Path,
) -> None:
    loaded = load_manifest(golden_manifest_path)
    doc = loaded.manifest.documents[0]
    settings = MCPBenchSettings(env="ci", data_dir=tmp_path / "data")
    state_paths: list[Path] = []

    def _build(
        _root: Path, _work: Path, state_file: Path, _prompt: str, _model: str | None
    ) -> tuple[list[str], dict[str, str]]:
        state_paths.append(state_file)
        return ["claude", "-p", "x"], {}

    def _corrupt_state(_cmd: list[str], **_kw: object) -> SubprocessOutcome:
        state_paths[0].write_text('{"doc_id": 42, "status": "bogus"}', encoding="utf-8")
        return SubprocessOutcome(
            returncode=0,
            stdout=json.dumps({"model": "claude-sonnet-x", "result": "done"}),
            stderr="",
            timed_out=False,
            duration_ms=5,
        )

    res = _execute_cli_doc(
        runner_name="claude_cli",
        binary_name="claude",
        default_model="claude-sonnet",
        loaded_manifest=loaded,
        doc=doc,
        settings=settings,
        model=None,
        offline=False,
        build_cmd_fn=_build,
        parse_fn=lambda out, rc, _snap: parse_claude_output(out, rc),
        run_fn=_corrupt_state,
    )
    assert res.status == "error"
    assert res.error_detail is not None
    assert res.error_detail.startswith("SessionStateError:")


def test_muse_loop_handles_tool_error_refusal_limit_and_turn_limit(
    golden_manifest_path: Path,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    loaded = load_manifest(golden_manifest_path)
    doc = loaded.manifest.documents[0]
    field_name, expected = next(iter(doc.expected_fields.items()))
    temp_session = BenchSession(
        loaded_manifest=loaded,
        allowed_doc_ids=frozenset({doc.doc_id}),
        cache_dir=tmp_path / "cache",
    )
    page = asyncio.run(handle_get_page(temp_session, doc.doc_id, expected.page_num))
    tokens = _find_tokens_for_expected(
        [
            PageTokenOut(token_id=t.token_id, text=t.text, bbox_norm=t.bbox_norm)
            for t in page.tokens
        ],
        expected,
    )
    assert tokens

    def _make_resp(step: MuseToolStep, model: str) -> LLMResponse[MuseToolStep]:
        return LLMResponse[MuseToolStep](
            parsed=step,
            raw_text=step.model_dump_json(),
            provider="meta_muse",
            model=model,
            provider_request_id="req_test",
            usage=TokenUsage(
                input_tokens=10,
                output_tokens=5,
                cached_input_tokens=0,
                total_tokens=15,
                estimated_cost_usd=Decimal("0.000500"),
                pricing_version="test",
            ),
            latency_ms=5,
            attempts=1,
            prompt_sha256="a" * 64,
        )

    # 1. ToolError inside loop (bad page_num=999) is caught and agent recovers
    recovery_steps = iter(
        [
            MuseToolStep(tool_name="get_page", doc_id=doc.doc_id, page_num=999),
            MuseToolStep(
                tool_name="submit_extraction",
                doc_id=doc.doc_id,
                fields=[
                    MuseCandidateInput(
                        field_path=field_name,
                        value=str(expected.value),
                        value_type=expected.value_type,
                        currency=expected.currency,
                        page_num=expected.page_num,
                        token_ids=[t.token_id for t in tokens],
                        source_quote=" ".join(t.text for t in tokens),
                    )
                ],
            ),
        ]
    )
    monkeypatch.setattr(
        harness_mod,
        "call_structured",
        lambda req, **_kw: _make_resp(next(recovery_steps), req.model),
    )
    driver = get_driver("muse")
    rec_res = driver.execute_doc(
        loaded,
        doc,
        MCPBenchSettings(env="ci", data_dir=tmp_path / "data", max_turns=4),
        "muse-m1",
        False,
        uuid4(),
    )
    assert rec_res.status == "verified"

    # 2. Refusal limit reached terminates loop with status="refused"
    bad_step = MuseToolStep(tool_name="submit_extraction", doc_id=doc.doc_id, fields=[])
    monkeypatch.setattr(
        harness_mod,
        "call_structured",
        lambda req, **_kw: _make_resp(bad_step, req.model),
    )
    ref_res = driver.execute_doc(
        loaded,
        doc,
        MCPBenchSettings(env="ci", data_dir=tmp_path / "data", max_refusals=1, max_turns=5),
        "muse-m1",
        False,
        uuid4(),
    )
    assert ref_res.status == "refused"
    assert ref_res.session is not None
    assert ref_res.session.refusal_count == 2

    # 3. Turn limit reached without verified submission returns status="error"
    noop_step = MuseToolStep(tool_name="get_document", doc_id=doc.doc_id)
    monkeypatch.setattr(
        harness_mod,
        "call_structured",
        lambda req, **_kw: _make_resp(noop_step, req.model),
    )
    turn_res = driver.execute_doc(
        loaded,
        doc,
        MCPBenchSettings(env="ci", data_dir=tmp_path / "data", max_turns=2),
        "muse-m1",
        False,
        uuid4(),
    )
    assert turn_res.status == "error"
    assert "Turn limit reached" in (turn_res.error_detail or "")


def test_subprocess_output_streams_are_bounded_with_truncation_marker(tmp_path: Path) -> None:
    script = (
        "import sys; "
        "sys.stdout.write('A' * 1024); sys.stdout.flush(); "
        "sys.stderr.write('B' * 1024); sys.stderr.flush()"
    )
    outcome = run_isolated_subprocess(
        [sys.executable, "-c", script],
        cwd=tmp_path,
        env=build_isolated_env(),
        timeout_s=5.0,
        max_output_bytes=128,
    )
    assert outcome.returncode == 0
    assert "truncated at 128 bytes" in outcome.stdout
    assert "truncated at 128 bytes" in outcome.stderr
    assert outcome.stdout.startswith("A" * 128)
    assert outcome.stderr.startswith("B" * 128)
