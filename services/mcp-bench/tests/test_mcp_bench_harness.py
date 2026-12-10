import asyncio
import json
import sys
from decimal import Decimal
from pathlib import Path
from uuid import uuid4

import pytest

from llm_adapter.models import LLMRequest, LLMResponse, TokenUsage
from mcp_bench import harness as harness_mod
from mcp_bench.config import MCPBenchSettings
from mcp_bench.harness import (
    HarnessError,
    HarnessPreflightError,
    MuseCandidateInput,
    MuseToolStep,
    RunnerDriverSpec,
    _find_tokens_for_expected,
    _run_muse_loop_async,
    build_claude_invocation,
    build_codex_invocation,
    build_extraction_prompt,
    build_gemini_invocation,
    build_isolated_env,
    get_driver,
    list_drivers,
    normalize_runner_name,
    parse_claude_output,
    parse_codex_output,
    parse_gemini_output,
    probe_cli_version,
    register_driver,
    run_isolated_subprocess,
)
from mcp_bench.manifest import load_manifest
from mcp_bench.models import (
    DocSessionSnapshot,
    DriverExecutionResult,
    ExpectedFieldSpec,
    ManifestDocument,
    PageTokenOut,
)
from mcp_bench.server import BenchSession, handle_get_page


def test_driver_registry_and_domain_free_core() -> None:
    drivers = list_drivers()
    assert set(drivers) >= {"claude_cli", "codex_cli", "gemini_cli", "muse_api"}
    assert normalize_runner_name("claude") == "claude_cli"
    assert normalize_runner_name("codex") == "codex_cli"
    assert normalize_runner_name("gemini") == "gemini_cli"
    assert normalize_runner_name("muse") == "muse_api"

    with pytest.raises(HarnessError, match="Unknown runner"):
        normalize_runner_name("nonexistent_runner")

    src_dir = Path(__file__).resolve().parents[1] / "src" / "mcp_bench"
    for py_file in src_dir.glob("*.py"):
        text = py_file.read_text(encoding="utf-8").lower()
        for forbidden in ("invoice", "filing", "company"):
            assert forbidden not in text, f"Found {forbidden!r} in {py_file.name}"

    custom_doc = ManifestDocument(
        doc_id="d" * 64,
        doc_type="bill_of_lading",
        mime_type="application/pdf",
        file_path="bol.pdf",
        page_count=1,
        locale_hint="en_US",
        expected_fields={
            "port_of_loading": ExpectedFieldSpec(
                value="Rotterdam",
                value_type="string",
                currency=None,
                page_num=1,
                bbox_norm=(0.1, 0.1, 0.3, 0.2),
            )
        },
    )
    prompt = build_extraction_prompt(custom_doc)
    assert "bill_of_lading" in prompt
    assert "port_of_loading" in prompt
    assert "Rotterdam" not in prompt

    prev_registry = dict(harness_mod._DRIVER_REGISTRY)
    prev_aliases = dict(harness_mod._RUNNER_ALIASES)
    try:
        register_driver(
            RunnerDriverSpec(
                runner_name="custom_test_driver",
                billing_mode="subscription",
                default_model="custom-v1",
                probe_version=lambda _s: "custom-1.0",
                execute_doc=lambda _m, doc, _s, _mod, _off, _rid: DriverExecutionResult(
                    status="verified",
                    client_version="custom-1.0",
                    model_id="custom-v1",
                    billing_mode="subscription",
                    latency_ms=1,
                    session=DocSessionSnapshot(
                        doc_id=doc.doc_id,
                        status="verified",
                        attempts=1,
                        refusal_count=0,
                        total_submitted_candidates=0,
                        total_verified_candidates=0,
                    ),
                ),
            ),
            aliases=("custom_alias",),
        )
        assert get_driver("custom_alias").runner_name == "custom_test_driver"
    finally:
        harness_mod._DRIVER_REGISTRY.clear()
        harness_mod._DRIVER_REGISTRY.update(prev_registry)
        harness_mod._RUNNER_ALIASES.clear()
        harness_mod._RUNNER_ALIASES.update(prev_aliases)


def test_build_isolated_env_strips_secrets() -> None:
    fake_base = {
        "PATH": "/usr/bin:/bin",
        "HOME": "/tmp/home",
        "ANTHROPIC_API_KEY": "sk-ant-secret",
        "OPENAI_API_KEY": "sk-openai-secret",
        "GEMINI_API_KEY": "AIza-secret",
        "CODEX_API_KEY": "codex-secret",
        "MUSE_API_KEY": "muse-secret",
        "DATABASE_URL": "postgres://user:pass@host/db",
    }
    isolated = build_isolated_env(
        extra_env={"CODEX_HOME": "/tmp/codex", "OPENAI_API_KEY": "sneaky"},
        base_env=fake_base,
    )
    assert isolated["PATH"] == "/usr/bin:/bin"
    assert isolated["CODEX_HOME"] == "/tmp/codex"
    for secret_key in (
        "ANTHROPIC_API_KEY",
        "OPENAI_API_KEY",
        "GEMINI_API_KEY",
        "CODEX_API_KEY",
        "MUSE_API_KEY",
        "DATABASE_URL",
    ):
        assert secret_key not in isolated


def test_cli_invocation_builders(tmp_path: Path) -> None:
    manifest_path = tmp_path / "manifest.json"
    doc_id = "e" * 64
    state_file = tmp_path / "state.json"

    claude_cfg = tmp_path / "claude_mcp.json"
    claude_cmd = build_claude_invocation(
        prompt="extract",
        mcp_config_path=claude_cfg,
        manifest_path=manifest_path,
        doc_id=doc_id,
        state_file=state_file,
        model="sonnet",
        max_turns=10,
    )
    assert "--bare" not in claude_cmd
    assert "--strict-mcp-config" in claude_cmd
    assert "--tools" in claude_cmd
    assert "--no-session-persistence" in claude_cmd
    cfg_data = json.loads(claude_cfg.read_text(encoding="utf-8"))
    assert "mcp_bench" in cfg_data["mcpServers"]

    fake_home = tmp_path / "real_home"
    (fake_home / ".codex").mkdir(parents=True)
    (fake_home / ".codex" / "auth.json").write_text('{"token":"sub"}', encoding="utf-8")
    codex_home = tmp_path / "isolated_codex"
    codex_cmd = build_codex_invocation(
        prompt="extract",
        codex_home=codex_home,
        manifest_path=manifest_path,
        doc_id=doc_id,
        state_file=state_file,
        model="o3",
        source_home=fake_home,
    )
    assert codex_cmd[:5] == ["codex", "exec", "--json", "--ephemeral", "--skip-git-repo-check"]
    assert (codex_home / "auth.json").is_file()
    toml_text = (codex_home / "config.toml").read_text(encoding="utf-8")
    assert "[mcp_servers.mcp_bench]" in toml_text
    assert "required = true" in toml_text
    assert "startup_timeout_sec = 30" in toml_text

    gemini_work = tmp_path / "gemini_work"
    gemini_work.mkdir()
    gemini_cmd = build_gemini_invocation(
        prompt="extract",
        work_dir=gemini_work,
        manifest_path=manifest_path,
        doc_id=doc_id,
        state_file=state_file,
        model="gemini-2.5-pro",
        max_refusals=5,
        cache_dir=tmp_path / "cache",
    )
    assert "yolo" not in gemini_cmd
    approval_idx = gemini_cmd.index("--approval-mode")
    assert gemini_cmd[approval_idx + 1] == "default"
    assert "--allowed-mcp-server-names" in gemini_cmd
    assert "--allowed-tools" in gemini_cmd
    assert "mcp_mcp_bench_get_document" in gemini_cmd
    gemini_settings = json.loads(
        (gemini_work / ".gemini" / "settings.json").read_text(encoding="utf-8")
    )
    assert gemini_settings["tools"]["core"] == []
    assert "run_shell_command" in gemini_settings["tools"]["exclude"]
    assert "read_file" in gemini_settings["tools"]["exclude"]
    assert "write_file" in gemini_settings["tools"]["exclude"]
    assert "google_web_search" in gemini_settings["tools"]["exclude"]
    assert gemini_settings["mcp"]["allowed"] == ["mcp_bench"]
    assert gemini_settings["mcpServers"]["mcp_bench"]["trust"] is True
    serve_args = gemini_settings["mcpServers"]["mcp_bench"]["args"]
    assert "--max-refusals" in serve_args
    assert serve_args[serve_args.index("--max-refusals") + 1] == "5"
    assert "--cache-dir" in serve_args


def test_cli_output_parsers_handle_errors_and_metrics() -> None:
    claude_err = parse_claude_output(
        json.dumps({"type": "system", "mcp_server_errors": ["bad mcp config"]}),
        0,
    )
    assert not claude_err.ok
    assert "mcp_server_errors" in (claude_err.error_detail or "")

    claude_ok = parse_claude_output(
        json.dumps(
            {
                "type": "result",
                "result": "done",
                "usage": {"input_tokens": 120, "output_tokens": 45},
                "modelUsage": {"claude-sonnet-4": {}},
            }
        ),
        0,
    )
    assert claude_ok.ok
    assert claude_ok.input_tokens == 120
    assert claude_ok.output_tokens == 45
    assert claude_ok.model_id == "claude-sonnet-4"

    codex_empty = parse_codex_output("", 0, None)
    assert not codex_empty.ok
    assert "empty final message" in (codex_empty.error_detail or "")

    codex_ok = parse_codex_output(
        "\n".join(
            [
                json.dumps(
                    {"type": "item.completed", "item": {"type": "agent_message", "text": "ok"}}
                ),
                json.dumps(
                    {"type": "turn.completed", "usage": {"input_tokens": 80, "output_tokens": 22}}
                ),
            ]
        ),
        0,
        None,
    )
    assert codex_ok.ok
    assert codex_ok.input_tokens == 80
    assert codex_ok.output_tokens == 22

    assert "42" in (parse_gemini_output("", 42).error_detail or "")
    assert "53" in (parse_gemini_output("", 53).error_detail or "")
    gemini_ok = parse_gemini_output(
        json.dumps(
            {
                "response": "submitted",
                "stats": {
                    "models": {"gemini-2.5-pro": {"tokens": {"input": 90, "candidates": 30}}}
                },
            }
        ),
        0,
    )
    assert gemini_ok.ok
    assert gemini_ok.input_tokens == 90
    assert gemini_ok.output_tokens == 30
    assert gemini_ok.model_id == "gemini-2.5-pro"


def test_preflight_probe_missing_binary_and_subprocess_timeout(tmp_path: Path) -> None:
    settings = MCPBenchSettings(env="ci")
    with pytest.raises(HarnessPreflightError, match="not found on PATH"):
        probe_cli_version("missing_cli_bin", settings, which_fn=lambda _name: None)

    outcome = run_isolated_subprocess(
        [sys.executable, "-c", "import time; time.sleep(5)"],
        cwd=tmp_path,
        env=build_isolated_env(),
        timeout_s=0.15,
    )
    assert outcome.timed_out is True
    assert outcome.returncode is None


def test_muse_api_in_process_tool_loop_with_mocked_adapter(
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

    steps = iter(
        [
            MuseToolStep(tool_name="get_document", doc_id=doc.doc_id),
            MuseToolStep(tool_name="get_page", doc_id=doc.doc_id, page_num=expected.page_num),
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
                        token_ids=["p1_t9999"],
                        source_quote="wrong",
                    )
                ],
            ),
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

    run_id = uuid4()
    request_keys: list[str] = []

    def _fake_call_structured(
        req: LLMRequest[MuseToolStep], **_kwargs: object
    ) -> LLMResponse[MuseToolStep]:
        assert req.provider == "meta_muse"
        assert req.model == "muse-test"
        assert req.caller_service == "mcp-bench"
        assert req.run_id == run_id
        assert req.response_schema is MuseToolStep
        assert req.idempotency_key is not None
        request_keys.append(req.idempotency_key)
        step = next(steps)
        return LLMResponse[MuseToolStep](
            parsed=step,
            raw_text=step.model_dump_json(),
            provider="meta_muse",
            model=req.model,
            provider_request_id="req_test",
            usage=TokenUsage(
                input_tokens=50,
                output_tokens=20,
                cached_input_tokens=0,
                total_tokens=70,
                estimated_cost_usd=Decimal("0.001200"),
                pricing_version="test",
            ),
            latency_ms=15,
            attempts=1,
            prompt_sha256="f" * 64,
        )

    monkeypatch.setattr(harness_mod, "call_structured", _fake_call_structured)
    driver = get_driver("muse")
    res = driver.execute_doc(
        loaded,
        doc,
        MCPBenchSettings(env="ci", data_dir=tmp_path / "data"),
        "muse-test",
        False,
        run_id,
    )
    assert request_keys == [f"mcp-bench:{run_id}:{doc.doc_id}:t{turn}" for turn in range(1, 5)]
    assert res.status == "verified"
    assert res.input_tokens == 200
    assert res.output_tokens == 80
    assert res.cost_usd == Decimal("0.004800")
    assert res.session is not None
    assert res.session.refusal_count == 1
    assert res.session.attempts == 2


def test_muse_scale_citation_deadline_and_tool_output_budget(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import hashlib

    import pymupdf

    pdf_doc = pymupdf.open()
    page = pdf_doc.new_page(width=612, height=792)
    page.insert_text((72, 100), "Values in thousands Revenue 125", fontsize=12)
    pdf_bytes = pdf_doc.tobytes()
    pdf_doc.close()

    doc_id = hashlib.sha256(pdf_bytes).hexdigest()
    (tmp_path / f"{doc_id}.pdf").write_bytes(pdf_bytes)
    manifest_path = tmp_path / "manifest.json"
    manifest_path.write_text(
        json.dumps(
            {
                "golden_set_id": "scale-v1",
                "documents": [
                    {
                        "doc_id": doc_id,
                        "doc_type": "custom_doc",
                        "mime_type": "application/pdf",
                        "file_path": f"{doc_id}.pdf",
                        "page_count": 1,
                        "expected_fields": {
                            "revenue": {
                                "value": 125000.0,
                                "value_type": "currency",
                                "currency": "USD",
                                "page_num": 1,
                                "bbox_norm": [0.1, 0.1, 0.7, 0.2],
                            }
                        },
                    }
                ],
            }
        ),
        encoding="utf-8",
    )
    loaded = load_manifest(manifest_path)
    doc = loaded.manifest.documents[0]
    session = BenchSession(loaded_manifest=loaded, cache_dir=tmp_path / "cache")
    page_out = asyncio.run(handle_get_page(session, doc_id, 1))
    by_text = {t.text: t for t in page_out.tokens}

    def _make_resp(step: MuseToolStep, model: str) -> LLMResponse[MuseToolStep]:
        return LLMResponse[MuseToolStep](
            parsed=step,
            raw_text=step.model_dump_json(),
            provider="meta_muse",
            model=model,
            provider_request_id="req_scale",
            usage=TokenUsage(
                input_tokens=10,
                output_tokens=5,
                cached_input_tokens=0,
                total_tokens=15,
                estimated_cost_usd=Decimal("0.000100"),
                pricing_version="test",
            ),
            latency_ms=5,
            attempts=1,
            prompt_sha256="b" * 64,
        )

    # 1. Scale citation forwarded cleanly when scale_factor != 1
    scale_step = MuseToolStep(
        tool_name="submit_extraction",
        doc_id=doc_id,
        fields=[
            MuseCandidateInput(
                field_path="revenue",
                value="125",
                value_type="currency",
                currency="USD",
                scale_factor=1000,
                scale_citation_page_num=1,
                scale_citation_token_ids=[by_text["thousands"].token_id],
                scale_citation_quote="thousands",
                page_num=1,
                token_ids=[by_text["125"].token_id],
                source_quote="125",
            )
        ],
    )
    monkeypatch.setattr(
        harness_mod,
        "call_structured",
        lambda req, **_kw: _make_resp(scale_step, req.model),
    )
    driver = get_driver("muse")
    res = driver.execute_doc(
        loaded,
        doc,
        MCPBenchSettings(env="ci", data_dir=tmp_path / "data"),
        "muse-m1",
        False,
        uuid4(),
    )
    assert res.status == "verified"
    assert res.session is not None
    assert res.session.verified_fields[0].scale_factor == 1000

    # 2. Cumulative tool-output budget exceeded stops the loop cleanly
    page_step = MuseToolStep(tool_name="get_page", doc_id=doc_id, page_num=1)
    monkeypatch.setattr(
        harness_mod,
        "call_structured",
        lambda req, **_kw: _make_resp(page_step, req.model),
    )
    budget_res = asyncio.run(
        _run_muse_loop_async(
            loaded,
            doc,
            MCPBenchSettings(env="ci", data_dir=tmp_path / "data", max_turns=5),
            "muse-m1",
            uuid4(),
            max_tool_output_chars=50,
        )
    )
    assert budget_res.status == "error"
    assert "budget exceeded" in (budget_res.error_detail or "")

    # 3. Wall-clock deadline maps to status="timeout"
    import time

    def _slow_call(req: LLMRequest[MuseToolStep], **_kw: object) -> LLMResponse[MuseToolStep]:
        time.sleep(0.15)
        return _make_resp(page_step, req.model)

    monkeypatch.setattr(harness_mod, "call_structured", _slow_call)
    timeout_res = driver.execute_doc(
        loaded,
        doc,
        MCPBenchSettings(env="ci", data_dir=tmp_path / "data", cli_timeout_s=0.05, max_turns=3),
        "muse-m1",
        False,
        uuid4(),
    )
    assert timeout_res.status == "timeout"
