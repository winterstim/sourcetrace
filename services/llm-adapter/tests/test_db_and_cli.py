import asyncio
import json
import subprocess
import sys
from decimal import Decimal
from typing import Any
from uuid import uuid4

import httpx
import pytest
import respx
from pydantic import BaseModel, SecretStr

from llm_adapter import (
    LLMAdapterSettings,
    LLMRequest,
    Message,
    ProviderRefusalError,
    ProviderTimeoutError,
    SchemaValidationError,
    acall_structured,
    call_structured,
    compute_prompt_sha256,
)
from llm_adapter.__main__ import main
from llm_adapter.client import call_structured as real_call_structured
from sourcetrace_platform.db import get_connection


class _DbTestOut(BaseModel):
    status: str


def _db_settings(dsn: str) -> LLMAdapterSettings:
    return LLMAdapterSettings(
        env="ci",
        database_url=SecretStr(dsn),
        llm_api_key=SecretStr("sk-db-test-openai-9999"),
    )


def _openai_payload(text: str) -> dict[str, object]:
    return {
        "id": "resp_db_1",
        "object": "response",
        "created_at": 1700000000,
        "status": "completed",
        "model": "gpt-4o",
        "output": [
            {
                "id": "msg_1",
                "type": "message",
                "status": "completed",
                "role": "assistant",
                "content": [{"type": "output_text", "text": text, "annotations": []}],
            }
        ],
        "usage": {"input_tokens": 1000, "output_tokens": 200, "total_tokens": 1200},
    }


def test_call_log_writes_attempts_1_2_3_and_idempotency_conflict(
    clean_llm_adapter_db: str,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr("tenacity.nap.time.sleep", lambda _: None)
    settings = _db_settings(clean_llm_adapter_db)
    run_id = uuid4()
    secret_prompt = "RAW_CONFIDENTIAL_PROMPT_TEXT_DO_NOT_STORE"
    req = LLMRequest[_DbTestOut](
        provider="openai",
        model="gpt-4o",
        messages=[Message(role="user", content=secret_prompt)],
        response_schema=_DbTestOut,
        max_retries=3,
        caller_service="extract",
        run_id=run_id,
        idempotency_key="item-123:v1",
    )
    expected_sha = compute_prompt_sha256(req)

    with respx.mock as mock:
        mock.post("https://api.openai.com/v1/responses").mock(
            side_effect=[
                httpx.Response(
                    429,
                    headers={"Retry-After": "0.1"},
                    json={"error": {"message": "429"}},
                ),
                httpx.Response(503, json={"error": {"message": "503"}}),
                httpx.Response(200, json=_openai_payload('{"status": "done"}')),
            ]
        )
        with httpx.Client() as client:
            resp = call_structured(req, settings=settings, http_client=client)

    assert resp.attempts == 3

    # Repeat call with identical idempotency_key -> conflict handled cleanly without UniqueViolation
    with respx.mock as mock:
        mock.post("https://api.openai.com/v1/responses").mock(
            return_value=httpx.Response(200, json=_openai_payload('{"status": "done"}'))
        )
        with httpx.Client() as client:
            call_structured(req, settings=settings, http_client=client)

    with get_connection("llm_adapter", settings=settings) as conn:
        rows = conn.execute(
            """
            SELECT attempt, caller_service, provider, model, prompt_sha256, schema_name,
                   status, input_tokens, output_tokens, estimated_cost_usd, latency_ms, error_type
            FROM llm_adapter.call_log
            WHERE idempotency_key = %s
            ORDER BY attempt
            """,
            ("item-123:v1",),
        ).fetchall()

    assert len(rows) == 3
    assert rows[0][:10] == (
        1,
        "extract",
        "openai",
        "gpt-4o",
        expected_sha,
        "_DbTestOut",
        "rate_limited",
        None,
        None,
        None,
    )
    assert rows[0][10] >= 0
    assert rows[0][11] == "RateLimitError"

    assert rows[1][:10] == (
        2,
        "extract",
        "openai",
        "gpt-4o",
        expected_sha,
        "_DbTestOut",
        "error",
        None,
        None,
        None,
    )
    assert rows[1][10] >= 0
    assert rows[1][11] == "ProviderHTTPError"

    assert rows[2][:10] == (
        3,
        "extract",
        "openai",
        "gpt-4o",
        expected_sha,
        "_DbTestOut",
        "ok",
        1000,
        200,
        Decimal("0.004500"),
    )
    assert rows[2][10] >= 0
    assert rows[2][11] is None

    serialized_rows = repr(rows)
    assert secret_prompt not in serialized_rows
    assert "sk-db-test-openai-9999" not in serialized_rows
    assert '{"status": "done"}' not in serialized_rows


def test_call_log_records_refusal_schema_error_timeout_and_async_retries(
    clean_llm_adapter_db: str,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr("tenacity.nap.time.sleep", lambda _: None)

    async def _fake_sleep(_: float) -> None:
        return None

    monkeypatch.setattr(asyncio, "sleep", _fake_sleep)

    settings = _db_settings(clean_llm_adapter_db)
    run_id = uuid4()

    req_refusal = LLMRequest[_DbTestOut](
        provider="openai",
        model="gpt-4o",
        messages=[Message(role="user", content="refuse this")],
        response_schema=_DbTestOut,
        caller_service="clean-reconcile",
        run_id=run_id,
    )
    with respx.mock as mock:
        mock.post("https://api.openai.com/v1/responses").mock(
            return_value=httpx.Response(
                200,
                json={
                    "id": "resp_ref",
                    "object": "response",
                    "created_at": 1700000000,
                    "status": "completed",
                    "model": "gpt-4o",
                    "output": [
                        {
                            "id": "msg_r",
                            "type": "message",
                            "status": "completed",
                            "role": "assistant",
                            "content": [{"type": "refusal", "refusal": "disallowed"}],
                        }
                    ],
                    "usage": {"input_tokens": 12, "output_tokens": 4, "total_tokens": 16},
                },
            )
        )
        with httpx.Client() as client, pytest.raises(ProviderRefusalError):
            call_structured(req_refusal, settings=settings, http_client=client)

    req_bad = LLMRequest[_DbTestOut](
        provider="openai",
        model="gpt-4o",
        messages=[Message(role="user", content="bad json")],
        response_schema=_DbTestOut,
        caller_service="mcp-bench",
        run_id=run_id,
    )
    with respx.mock as mock:
        mock.post("https://api.openai.com/v1/responses").mock(
            return_value=httpx.Response(200, json=_openai_payload("not-json"))
        )
        with httpx.Client() as client, pytest.raises(SchemaValidationError):
            call_structured(req_bad, settings=settings, http_client=client)

    req_timeout = LLMRequest[_DbTestOut](
        provider="openai",
        model="gpt-4o",
        messages=[Message(role="user", content="timeout")],
        response_schema=_DbTestOut,
        max_retries=0,
        caller_service="llm-adapter",
        run_id=run_id,
    )
    with respx.mock as mock:
        mock.post("https://api.openai.com/v1/responses").mock(
            side_effect=httpx.ReadTimeout("timed out")
        )
        with httpx.Client() as client, pytest.raises(ProviderTimeoutError):
            call_structured(req_timeout, settings=settings, http_client=client)

    async def _run_async() -> None:
        req_ok = LLMRequest[_DbTestOut](
            provider="openai",
            model="gpt-4o",
            messages=[Message(role="user", content="async ok")],
            response_schema=_DbTestOut,
            max_retries=1,
            caller_service="llm-adapter",
            run_id=run_id,
            idempotency_key="async-retry:v1",
        )
        with respx.mock as mock:
            mock.post("https://api.openai.com/v1/responses").mock(
                side_effect=[
                    httpx.Response(503, json={"error": {"message": "503"}}),
                    httpx.Response(200, json=_openai_payload('{"status": "async_ok"}')),
                ]
            )
            async with httpx.AsyncClient() as client:
                resp = await acall_structured(req_ok, settings=settings, http_client=client)
        assert resp.parsed == _DbTestOut(status="async_ok")
        assert resp.attempts == 2

    asyncio.run(_run_async())

    with get_connection("llm_adapter", settings=settings) as conn:
        rows = conn.execute(
            "SELECT attempt, status, error_type FROM llm_adapter.call_log "
            "WHERE run_id = %s ORDER BY created_at, attempt",
            (run_id,),
        ).fetchall()
    assert rows == [
        (1, "refused", "ProviderRefusalError"),
        (1, "schema_error", "SchemaValidationError"),
        (1, "error", "ProviderTimeoutError"),
        (1, "error", "ProviderHTTPError"),
        (2, "ok", None),
    ]


def test_db_logging_skips_cleanly_when_database_url_unset(
    isolated_env: None,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def _fail_connect(*_args: object, **_kwargs: object) -> object:
        raise AssertionError("get_connection must not be called when DATABASE_URL is unset")

    monkeypatch.setattr("llm_adapter.call_log.get_connection", _fail_connect)

    for db_val in (None, SecretStr(""), SecretStr("   ")):
        settings = LLMAdapterSettings(
            _env_file=None,
            database_url=db_val,
            llm_api_key=SecretStr("sk-no-db-test"),
        )
        req = LLMRequest[_DbTestOut](
            provider="openai",
            model="gpt-4o",
            messages=[Message(role="user", content="no db")],
            response_schema=_DbTestOut,
            caller_service="llm-adapter",
            run_id=uuid4(),
        )
        with respx.mock as mock:
            mock.post("https://api.openai.com/v1/responses").mock(
                return_value=httpx.Response(200, json=_openai_payload('{"status": "no_db_ok"}'))
            )
            with httpx.Client() as client:
                resp = call_structured(req, settings=settings, http_client=client)
        assert resp.parsed == _DbTestOut(status="no_db_ok")

    async def _run_async() -> None:
        settings = LLMAdapterSettings(
            _env_file=None,
            database_url=None,
            llm_api_key=SecretStr("sk-no-db-test"),
        )
        req = LLMRequest[_DbTestOut](
            provider="openai",
            model="gpt-4o",
            messages=[Message(role="user", content="no db async")],
            response_schema=_DbTestOut,
            caller_service="llm-adapter",
            run_id=uuid4(),
        )
        with respx.mock as mock:
            mock.post("https://api.openai.com/v1/responses").mock(
                return_value=httpx.Response(200, json=_openai_payload('{"status": "no_db_async"}'))
            )
            async with httpx.AsyncClient() as client:
                resp = await acall_structured(req, settings=settings, http_client=client)
        assert resp.parsed == _DbTestOut(status="no_db_async")

    asyncio.run(_run_async())


def test_cli_help_and_smoke_writes_pipeline_runs_and_call_log(
    clean_llm_adapter_db: str,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    help_proc = subprocess.run(
        [sys.executable, "-m", "llm_adapter", "smoke", "--help"],
        capture_output=True,
        text=True,
        check=False,
    )
    assert help_proc.returncode == 0
    assert "--provider" in help_proc.stdout
    assert "--model" in help_proc.stdout

    monkeypatch.setenv("LLM_API_KEY", "sk-cli-smoke-secret")

    with respx.mock as mock:
        mock.post("https://api.openai.com/v1/responses").mock(
            return_value=httpx.Response(200, json=_openai_payload('{"ok": true, "echo": "pong"}'))
        )
        with httpx.Client() as client:
            monkeypatch.setattr(
                "llm_adapter.__main__.call_structured",
                lambda req, settings=None: real_call_structured(
                    req, settings=settings, http_client=client
                ),
            )
            rc = main(["smoke", "--provider", "openai", "--model", "gpt-4o"])

    assert rc == 0
    out = json.loads(capsys.readouterr().out)
    assert out["provider"] == "openai"
    assert out["model"] == "gpt-4o"
    assert out["parsed"] == {"ok": True, "echo": "pong"}
    assert "sk-cli-smoke-secret" not in json.dumps(out)

    settings = _db_settings(clean_llm_adapter_db)
    with get_connection("llm_adapter", settings=settings) as conn:
        run_row = conn.execute(
            "SELECT run_id, service_name, status, metrics_json FROM platform.pipeline_runs "
            "WHERE service_name = 'llm_adapter' ORDER BY started_at DESC LIMIT 1"
        ).fetchone()
        assert run_row is not None
        run_id, service_name, run_status, metrics_json = run_row
        assert service_name == "llm_adapter"
        assert run_status == "completed"
        assert metrics_json["provider"] == "openai"
        assert metrics_json["model"] == "gpt-4o"

        log_row = conn.execute(
            "SELECT caller_service, provider, model, status, input_tokens, output_tokens, "
            "estimated_cost_usd FROM llm_adapter.call_log WHERE run_id = %s",
            (run_id,),
        ).fetchone()
        assert log_row is not None
        assert log_row == (
            "llm-adapter",
            "openai",
            "gpt-4o",
            "ok",
            1000,
            200,
            Decimal("0.004500"),
        )


def test_cli_smoke_failure_returns_nonzero_and_marks_run_failed(
    clean_llm_adapter_db: str,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    monkeypatch.setenv("LLM_API_KEY", "sk-cli-fail-secret")
    monkeypatch.setattr(
        "llm_adapter.__main__.LLMAdapterSettings",
        lambda: LLMAdapterSettings(_env_file=None, database_url=SecretStr(clean_llm_adapter_db)),
    )

    with respx.mock as mock:
        mock.post("https://api.openai.com/v1/responses").mock(
            return_value=httpx.Response(
                401,
                json={"error": {"message": "Bad key sk-cli-fail-secret"}},
            )
        )
        with httpx.Client() as client:
            monkeypatch.setattr(
                "llm_adapter.__main__.call_structured",
                lambda req, settings=None: real_call_structured(
                    req, settings=settings, http_client=client
                ),
            )
            rc = main(["smoke", "--provider", "openai", "--model", "gpt-4o"])

    assert rc == 1
    captured = capsys.readouterr()
    err_lines = [line for line in captured.err.strip().splitlines() if line.strip()]
    err_payload: dict[str, Any] = json.loads(err_lines[-1])
    assert err_payload["error"] == "ProviderHTTPError"
    assert "sk-cli-fail-secret" not in captured.err

    settings = _db_settings(clean_llm_adapter_db)
    with get_connection("llm_adapter", settings=settings) as conn:
        run_row = conn.execute(
            "SELECT status FROM platform.pipeline_runs "
            "WHERE service_name = 'llm_adapter' ORDER BY started_at DESC LIMIT 1"
        ).fetchone()
    assert run_row == ("failed",)


def test_build_failure_record_only_falls_back_to_llm_model_for_the_configured_provider() -> None:
    from llm_adapter.client import _build_failure_record
    from llm_adapter.models import ProviderTimeoutError

    settings = LLMAdapterSettings(
        _env_file=None,
        env="ci",
        database_url=None,
        llm_provider="openai_compatible",
        llm_model="  compat-only  ",
    )
    req_oai = LLMRequest[_DbTestOut](
        provider="openai",
        model="   ",
        messages=[Message(role="user", content="hello")],
        response_schema=_DbTestOut,
        caller_service="llm-adapter",
        run_id=uuid4(),
    )
    rec_oai = _build_failure_record(
        req_oai,
        ProviderTimeoutError("timeout"),
        settings=settings,
        prompt_sha256="a" * 64,
        attempt_num=1,
        attempt_latency_ms=10,
    )
    assert rec_oai.model == "unknown"

    req_compat = req_oai.model_copy(update={"provider": "openai_compatible"})
    rec_compat = _build_failure_record(
        req_compat,
        ProviderTimeoutError("timeout"),
        settings=settings,
        prompt_sha256="a" * 64,
        attempt_num=1,
        attempt_latency_ms=10,
    )
    assert rec_compat.model == "compat-only"
