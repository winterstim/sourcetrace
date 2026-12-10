import ast
import inspect
import io
import tomllib
import traceback
from decimal import Decimal
from pathlib import Path
from typing import Literal, get_args, get_origin
from uuid import uuid4

import httpx
import psycopg
import pytest
import respx
from pydantic import BaseModel, SecretStr, ValidationError

import llm_adapter
from llm_adapter import (
    AdapterError,
    CallerService,
    LLMAdapterSettings,
    LLMRequest,
    LLMResponse,
    MediaPart,
    Message,
    MissingApiKeyError,
    ProviderHTTPError,
    ProviderName,
    ProviderRefusalError,
    ProviderTimeoutError,
    RateLimitError,
    SchemaValidationError,
    TokenUsage,
    acall_structured,
    call_structured,
)
from sourcetrace_platform.db import get_connection
from sourcetrace_platform.logging import configure_logging


class _SampleOut(BaseModel):
    flag: bool


def test_secrets_and_raw_prompts_never_logged_or_leaked_across_providers_and_db(
    clean_llm_adapter_db: str,
    caplog: pytest.LogCaptureFixture,
    capsys: pytest.CaptureFixture[str],
) -> None:
    secret_openai = "sk-super-secret-openai-9999"
    secret_ant = "anthropic-super-secret-8888"
    secret_gem = "AIzaSuperSecretGemini7777"
    secret_muse = "muse-super-secret-6666"
    secret_model = "model-super-secret-5555"
    raw_prompt = "CONFIDENTIAL_PROMPT_SHOULD_NOT_BE_LOGGED"
    raw_bad_payload = '{"flag": "RAW_PAYLOAD_SECRET_' + secret_openai + '"}'

    settings = LLMAdapterSettings(
        env="ci",
        database_url=SecretStr(clean_llm_adapter_db),
        openai_api_key=SecretStr(f"  {secret_openai}  "),
        anthropic_api_key=SecretStr(secret_ant),
        gemini_api_key=SecretStr(secret_gem),
        muse_api_key=SecretStr(secret_muse),
        model_api_key=SecretStr(secret_model),
    )
    log_stream = io.StringIO()
    configure_logging("llm_adapter", settings, stream=log_stream)
    run_id = uuid4()

    provider_cases: list[tuple[ProviderName, str, str, str]] = [
        ("openai", "gpt-4o", "https://api.openai.com/v1/responses", secret_openai),
        ("anthropic", "claude-sonnet-4-5", "https://api.anthropic.com/v1/messages", secret_ant),
        (
            "google",
            "gemini-2.5-flash",
            "https://generativelanguage.googleapis.com/v1/models/gemini-2.5-flash:generateContent",
            secret_gem,
        ),
        ("meta_muse", "meta-muse-v1", "https://api.meta.ai/v1/chat/completions", secret_muse),
    ]

    error_messages: list[str] = []

    # OpenAI success + schema error
    req_oai = LLMRequest[_SampleOut](
        provider="openai",
        model="gpt-4o",
        messages=[Message(role="user", content=raw_prompt)],
        response_schema=_SampleOut,
        max_retries=0,
        caller_service="llm-adapter",
        run_id=run_id,
    )
    with respx.mock as mock:
        mock.post("https://api.openai.com/v1/responses").mock(
            return_value=httpx.Response(
                200,
                json={
                    "id": "resp_sec_1",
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
                            "content": [
                                {"type": "output_text", "text": '{"flag": true}', "annotations": []}
                            ],
                        }
                    ],
                    "usage": {"input_tokens": 5, "output_tokens": 3, "total_tokens": 8},
                },
            )
        )
        with httpx.Client() as client:
            call_structured(req_oai, settings=settings, http_client=client)

    with respx.mock as mock:
        mock.post("https://api.openai.com/v1/responses").mock(
            return_value=httpx.Response(
                200,
                json={
                    "id": "resp_sec_bad",
                    "object": "response",
                    "created_at": 1700000000,
                    "status": "completed",
                    "model": "gpt-4o",
                    "output": [
                        {
                            "id": "msg_2",
                            "type": "message",
                            "status": "completed",
                            "role": "assistant",
                            "content": [
                                {"type": "output_text", "text": raw_bad_payload, "annotations": []}
                            ],
                        }
                    ],
                    "usage": {"input_tokens": 5, "output_tokens": 3, "total_tokens": 8},
                },
            )
        )
        with httpx.Client() as client, pytest.raises(SchemaValidationError) as schema_exc:
            call_structured(req_oai, settings=settings, http_client=client)
        error_messages.append(str(schema_exc.value))
        error_messages.append("".join(traceback.format_exception(schema_exc.value)))

    # All 4 providers: 401 HTTP error, 429 rate-limit, and timeout echoing fake keys
    for provider, model, url, secret_val in provider_cases:
        req = LLMRequest[_SampleOut](
            provider=provider,
            model=model,
            messages=[Message(role="user", content=raw_prompt)],
            response_schema=_SampleOut,
            max_retries=0,
            caller_service="llm-adapter",
            run_id=run_id,
        )
        with respx.mock as mock:
            mock.post(url).mock(
                return_value=httpx.Response(
                    401,
                    json={"error": {"message": f"Invalid token {secret_val}"}},
                )
            )
            with httpx.Client() as client, pytest.raises(ProviderHTTPError) as http_exc:
                call_structured(req, settings=settings, http_client=client)
            assert http_exc.value.__cause__ is None
            error_messages.append(str(http_exc.value))
            error_messages.append("".join(traceback.format_exception(http_exc.value)))

        with respx.mock as mock:
            mock.post(url).mock(
                return_value=httpx.Response(
                    429,
                    json={"error": {"message": f"Rate limited for {secret_val}"}},
                )
            )
            with httpx.Client() as client, pytest.raises(RateLimitError) as rl_exc:
                call_structured(req, settings=settings, http_client=client)
            assert rl_exc.value.__cause__ is None
            error_messages.append(str(rl_exc.value))
            error_messages.append("".join(traceback.format_exception(rl_exc.value)))

        with respx.mock as mock:
            mock.post(url).mock(side_effect=httpx.ReadTimeout(f"Timeout carrying {secret_val}"))
            with httpx.Client() as client, pytest.raises(ProviderTimeoutError) as to_exc:
                call_structured(req, settings=settings, http_client=client)
            assert to_exc.value.__cause__ is None
            error_messages.append(str(to_exc.value))
            error_messages.append("".join(traceback.format_exception(to_exc.value)))

    with get_connection("llm_adapter", settings=settings) as conn:
        db_rows = conn.execute(
            "SELECT call_id, run_id, caller_service, idempotency_key, attempt, provider, model, "
            "prompt_sha256, schema_name, status, input_tokens, output_tokens, estimated_cost_usd, "
            "latency_ms, error_type FROM llm_adapter.call_log WHERE run_id = %s",
            (run_id,),
        ).fetchall()
    assert len(db_rows) == 14

    captured = capsys.readouterr()
    combined_output = "\n".join(
        [
            log_stream.getvalue(),
            caplog.text,
            captured.out,
            captured.err,
            *error_messages,
            repr(db_rows),
        ]
    )
    for forbidden in (
        secret_openai,
        secret_ant,
        secret_gem,
        secret_muse,
        secret_model,
        raw_prompt,
        "RAW_PAYLOAD_SECRET_",
    ):
        assert forbidden not in combined_output


def test_contract_llm_adapter_is_domain_free_and_has_no_pdf_ocr_deps() -> None:
    service_root = Path(__file__).resolve().parents[1]
    src_dir = service_root / "src" / "llm_adapter"

    forbidden_terms = (
        "invoice",
        "filing",
        "company",
        "companies_house",
        "edgar",
        "sec_filing",
        "tesseract",
        "bbox_norm",
    )
    forbidden_imports = {
        "pymupdf",
        "fitz",
        "pdfplumber",
        "pytesseract",
        "PIL",
        "pillow",
        "core_verify",
        "bs4",
        "beautifulsoup4",
        "duckdb",
        "reportlab",
        "extract",
        "ingest_docs",
        "registry_sync",
        "clean_reconcile",
        "mcp_bench",
        "report",
    }

    for py_file in src_dir.glob("*.py"):
        source = py_file.read_text(encoding="utf-8")
        lowered = source.lower()
        for term in forbidden_terms:
            assert term not in lowered, f"Forbidden domain term {term!r} found in {py_file.name}"

        tree = ast.parse(source, filename=str(py_file))
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    top = alias.name.split(".")[0]
                    assert top not in forbidden_imports, (
                        f"Forbidden import {top!r} in {py_file.name}"
                    )
            elif isinstance(node, ast.ImportFrom) and node.module:
                top = node.module.split(".")[0]
                assert top not in forbidden_imports, f"Forbidden import {top!r} in {py_file.name}"

    pyproject_data = tomllib.loads((service_root / "pyproject.toml").read_text(encoding="utf-8"))
    deps = [str(d).lower() for d in pyproject_data["project"]["dependencies"]]
    forbidden_deps = ("pymupdf", "pdfplumber", "pytesseract", "pillow", "core-verify", "duckdb")
    for forbidden_dep in forbidden_deps:
        assert all(not dep.startswith(forbidden_dep) for dep in deps), (
            f"Forbidden dep: {forbidden_dep}"
        )


def test_contract_models_errors_and_entrypoints() -> None:
    expected_exports = {
        "call_structured",
        "acall_structured",
        "LLMRequest",
        "LLMResponse",
        "TokenUsage",
        "Message",
        "MediaPart",
        "ProviderName",
        "CallerService",
        "AdapterError",
        "MissingApiKeyError",
        "RateLimitError",
        "ProviderTimeoutError",
        "ProviderRefusalError",
        "SchemaValidationError",
        "ProviderHTTPError",
    }
    assert expected_exports.issubset(set(llm_adapter.__all__))

    assert get_origin(ProviderName) is Literal
    assert set(get_args(ProviderName)) == {"openai", "anthropic", "google", "meta_muse"}
    assert get_origin(CallerService) is Literal
    assert set(get_args(CallerService)) == {
        "extract",
        "clean-reconcile",
        "mcp-bench",
        "llm-adapter",
    }

    assert LLMRequest.model_config.get("extra") == "forbid"
    assert LLMResponse.model_config.get("extra") == "forbid"
    assert TokenUsage.model_config.get("extra") == "forbid"
    assert Message.model_config.get("extra") == "forbid"
    assert MediaPart.model_config.get("extra") == "forbid"

    assert set(LLMRequest.model_fields.keys()) == {
        "provider",
        "model",
        "messages",
        "response_schema",
        "temperature",
        "max_tokens",
        "timeout_s",
        "max_retries",
        "caller_service",
        "run_id",
        "idempotency_key",
    }
    assert LLMRequest.model_fields["temperature"].default == 0.0
    assert LLMRequest.model_fields["max_tokens"].default == 4096
    assert LLMRequest.model_fields["timeout_s"].default == 60.0
    assert LLMRequest.model_fields["max_retries"].default == 4
    assert LLMRequest.model_fields["idempotency_key"].default is None

    assert set(LLMResponse.model_fields.keys()) == {
        "parsed",
        "raw_text",
        "provider",
        "model",
        "provider_request_id",
        "usage",
        "latency_ms",
        "attempts",
        "prompt_sha256",
    }
    assert set(TokenUsage.model_fields.keys()) == {
        "input_tokens",
        "output_tokens",
        "cached_input_tokens",
        "total_tokens",
        "estimated_cost_usd",
        "pricing_version",
    }
    assert TokenUsage.model_fields["cached_input_tokens"].default == 0

    with pytest.raises(ValidationError):
        TokenUsage(
            input_tokens=1,
            output_tokens=1,
            total_tokens=2,
            estimated_cost_usd=Decimal("1234567.000000"),
            pricing_version="2026-12-09",
        )

    for err_cls in (
        MissingApiKeyError,
        RateLimitError,
        ProviderTimeoutError,
        ProviderRefusalError,
        SchemaValidationError,
        ProviderHTTPError,
    ):
        assert issubclass(err_cls, AdapterError)

    assert MissingApiKeyError("OPENAI_API_KEY").retryable is False
    assert RateLimitError("429").retryable is True
    assert ProviderTimeoutError("timeout").retryable is True
    assert ProviderRefusalError("safety").retryable is False
    assert SchemaValidationError("bad", raw_text="{}").retryable is False
    assert ProviderHTTPError("503", status_code=503, retryable=True).retryable is True
    assert ProviderHTTPError("400", status_code=400, retryable=False).retryable is False

    assert not inspect.iscoroutinefunction(call_structured)
    assert inspect.iscoroutinefunction(acall_structured)
    assert next(iter(inspect.signature(call_structured).parameters.keys())) == "request"
    assert next(iter(inspect.signature(acall_structured).parameters.keys())) == "request"

    for field_name in (
        "openai_api_key",
        "anthropic_api_key",
        "gemini_api_key",
        "muse_api_key",
        "model_api_key",
        "muse_base_url",
        "muse_model",
    ):
        assert field_name in LLMAdapterSettings.model_fields


def test_contract_call_log_postgres_schema_and_constraints(clean_llm_adapter_db: str) -> None:
    settings = LLMAdapterSettings(env="ci", database_url=SecretStr(clean_llm_adapter_db))
    with get_connection("llm_adapter", settings=settings) as conn:
        cols = conn.execute(
            """
            SELECT column_name, data_type, character_maximum_length,
                   numeric_precision, numeric_scale, is_nullable
            FROM information_schema.columns
            WHERE table_schema = 'llm_adapter' AND table_name = 'call_log'
            ORDER BY ordinal_position
            """
        ).fetchall()

        assert cols == [
            ("call_id", "uuid", None, None, None, "NO"),
            ("run_id", "uuid", None, None, None, "NO"),
            ("caller_service", "text", None, None, None, "NO"),
            ("idempotency_key", "text", None, None, None, "YES"),
            ("attempt", "integer", None, 32, 0, "NO"),
            ("provider", "text", None, None, None, "NO"),
            ("model", "text", None, None, None, "NO"),
            ("prompt_sha256", "character", 64, None, None, "NO"),
            ("schema_name", "text", None, None, None, "NO"),
            ("status", "text", None, None, None, "NO"),
            ("input_tokens", "integer", None, 32, 0, "YES"),
            ("output_tokens", "integer", None, 32, 0, "YES"),
            ("estimated_cost_usd", "numeric", None, 12, 6, "YES"),
            ("latency_ms", "integer", None, 32, 0, "YES"),
            ("error_type", "text", None, None, None, "YES"),
            ("created_at", "timestamp with time zone", None, None, None, "NO"),
        ]

        pk_cols = conn.execute(
            """
            SELECT kcu.column_name
            FROM information_schema.table_constraints tc
            JOIN information_schema.key_column_usage kcu
              ON tc.constraint_name = kcu.constraint_name
             AND tc.table_schema = kcu.table_schema
            WHERE tc.table_schema = 'llm_adapter'
              AND tc.table_name = 'call_log'
              AND tc.constraint_type = 'PRIMARY KEY'
            ORDER BY kcu.ordinal_position
            """
        ).fetchall()
        assert pk_cols == [("call_id",)]

        unique_cols = conn.execute(
            """
            SELECT kcu.column_name
            FROM information_schema.table_constraints tc
            JOIN information_schema.key_column_usage kcu
              ON tc.constraint_name = kcu.constraint_name
             AND tc.table_schema = kcu.table_schema
            WHERE tc.table_schema = 'llm_adapter'
              AND tc.table_name = 'call_log'
              AND tc.constraint_type = 'UNIQUE'
            ORDER BY kcu.ordinal_position
            """
        ).fetchall()
        assert unique_cols == [("idempotency_key",), ("attempt",)]

        idx = conn.execute(
            """
            SELECT indexname
            FROM pg_indexes
            WHERE schemaname = 'llm_adapter'
              AND tablename = 'call_log'
              AND indexname = 'idx_call_log_run_id'
            """
        ).fetchone()
        assert idx == ("idx_call_log_run_id",)

        run_id = uuid4()
        sha = "a" * 64
        for idx_s, valid_status in enumerate(
            ("ok", "refused", "schema_error", "rate_limited", "error"), start=1
        ):
            conn.execute(
                """
                INSERT INTO llm_adapter.call_log (
                    call_id, run_id, caller_service, idempotency_key, attempt,
                    provider, model, prompt_sha256, schema_name, status
                )
                VALUES (
                    %s, %s, 'llm-adapter', 'contract-check', %s,
                    'openai', 'gpt-4o', %s, '_SampleOut', %s
                )
                """,
                (uuid4(), run_id, idx_s, sha, valid_status),
            )
        conn.commit()

        # Duplicate (idempotency_key, attempt) must enforce UniqueViolation
        with pytest.raises(psycopg.errors.UniqueViolation), conn.transaction():
            conn.execute(
                """
                INSERT INTO llm_adapter.call_log (
                    call_id, run_id, caller_service, idempotency_key, attempt,
                    provider, model, prompt_sha256, schema_name, status
                )
                VALUES (
                    %s, %s, 'llm-adapter', 'contract-check', 1,
                    'openai', 'gpt-4o', %s, '_SampleOut', 'ok'
                )
                """,
                (uuid4(), run_id, sha),
            )

        # Invalid status values must enforce CheckViolation
        for bad_status in ("pending", "success", "unknown", ""):
            with pytest.raises(psycopg.errors.CheckViolation), conn.transaction():
                conn.execute(
                    """
                    INSERT INTO llm_adapter.call_log (
                        call_id, run_id, caller_service, idempotency_key, attempt,
                        provider, model, prompt_sha256, schema_name, status
                    )
                    VALUES (
                        %s, %s, 'llm-adapter', NULL, 1,
                        'openai', 'gpt-4o', %s, '_SampleOut', %s
                    )
                    """,
                    (uuid4(), run_id, sha, bad_status),
                )
