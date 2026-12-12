import asyncio
import base64
import json
from datetime import UTC, datetime, timedelta
from decimal import Decimal
from email.utils import format_datetime
from typing import Any, Literal, cast
from uuid import UUID, uuid4

import httpx
import httpx2
import pytest
import respx
from pydantic import BaseModel, SecretStr

from llm_adapter import (
    LLMAdapterSettings,
    LLMRequest,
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
    compute_prompt_sha256,
)
from llm_adapter import (
    drivers as llm_drivers,
)


class _ExtractionReply(BaseModel):
    answer: str
    confidence: int


class _RecursiveSchema(BaseModel):
    label: str
    child: "_RecursiveSchema | None" = None


_SHARED_RUN_ID = UUID("11111111-2222-3333-4444-555555555555")
_PNG_B64 = base64.b64encode(b"fake-png-bytes").decode("ascii")
_JPEG_B64 = base64.b64encode(b"fake-jpeg-bytes").decode("ascii")


def _make_settings(**overrides: object) -> LLMAdapterSettings:
    defaults: dict[str, object] = {
        "env": "ci",
        "database_url": None,
        "llm_api_key": SecretStr("test-key"),
        "llm_base_url": "https://llm.example.test/v1",
        "llm_model": "compat-model-default",
        "structured_output_overrides": "openai_compatible=native",
    }
    defaults.update(overrides)
    return LLMAdapterSettings(**defaults)  # type: ignore[arg-type]


def _make_request(
    provider: ProviderName,
    model: str,
    *,
    max_retries: int = 2,
    with_image: bool = False,
    image_mime: str = "image/png",
    run_id: UUID | None = None,
) -> LLMRequest[_ExtractionReply]:
    if with_image:
        b64 = _JPEG_B64 if image_mime == "image/jpeg" else _PNG_B64
        attachments = [
            MediaPart(
                mime_type=cast(Literal["image/png", "image/jpeg"], image_mime),
                data_b64=b64,
            )
        ]
    else:
        attachments = []

    return LLMRequest[_ExtractionReply](
        provider=provider,
        model=model,
        messages=[
            Message(role="system", content="Return JSON only."),
            Message(
                role="user",
                content="Give answer='ok' and confidence=9.",
                attachments=attachments,
            ),
        ],
        response_schema=_ExtractionReply,
        temperature=0.0,
        max_tokens=256,
        timeout_s=5.0,
        max_retries=max_retries,
        caller_service="llm-adapter",
        run_id=run_id or _SHARED_RUN_ID,
    )


def _openai_ok_json() -> dict[str, object]:
    return {
        "id": "resp_oai_1",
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
                    {
                        "type": "output_text",
                        "text": '{"answer": "ok", "confidence": 9}',
                        "annotations": [],
                    }
                ],
            }
        ],
        "usage": {
            "input_tokens": 100,
            "input_tokens_details": {"cached_tokens": 20},
            "output_tokens": 25,
            "output_tokens_details": {"reasoning_tokens": 0},
            "total_tokens": 125,
        },
    }


def _compat_ok_json() -> dict[str, object]:
    return {
        "id": "chat_compat_1",
        "object": "chat.completion",
        "created": 1700000000,
        "model": "compat-model-v1",
        "choices": [
            {
                "index": 0,
                "finish_reason": "stop",
                "message": {
                    "role": "assistant",
                    "content": '{"answer": "ok", "confidence": 9}',
                },
            }
        ],
        "usage": {"prompt_tokens": 80, "completion_tokens": 20, "total_tokens": 100},
    }


def _anthropic_ok_json() -> dict[str, object]:
    return {
        "id": "msg_ant_1",
        "type": "message",
        "role": "assistant",
        "model": "claude-sonnet-4-5",
        "content": [{"type": "text", "text": '{"answer": "ok", "confidence": 9}'}],
        "stop_reason": "end_turn",
        "stop_sequence": None,
        "usage": {
            "input_tokens": 60,
            "cache_read_input_tokens": 40,
            "cache_creation_input_tokens": 0,
            "output_tokens": 25,
        },
    }


def _google_ok_json() -> dict[str, object]:
    return {
        "responseId": "resp_gem_1",
        "candidates": [
            {
                "content": {
                    "role": "model",
                    "parts": [{"text": '{"answer": "ok", "confidence": 9}'}],
                },
                "finishReason": "STOP",
            }
        ],
        "usageMetadata": {
            "promptTokenCount": 100,
            "cachedContentTokenCount": 20,
            "candidatesTokenCount": 25,
            "totalTokenCount": 125,
        },
    }


_EXPECTED_PROVIDER_CASES: list[tuple[ProviderName, str, str, object, str, TokenUsage]] = [
    (
        "openai",
        "gpt-4o",
        "https://api.openai.com/v1/responses",
        _openai_ok_json,
        "resp_oai_1",
        TokenUsage(
            input_tokens=100,
            output_tokens=25,
            cached_input_tokens=20,
            total_tokens=125,
            estimated_cost_usd=Decimal("0.000475"),
            pricing_version="2026-12-09",
        ),
    ),
    (
        "openai_compatible",
        "compat-model-v1",
        "https://llm.example.test/v1/chat/completions",
        _compat_ok_json,
        "chat_compat_1",
        TokenUsage(
            input_tokens=80,
            output_tokens=20,
            cached_input_tokens=0,
            total_tokens=100,
            estimated_cost_usd=Decimal("0.000000"),
            pricing_version="2026-12-09",
        ),
    ),
    (
        "anthropic",
        "claude-sonnet-4-5",
        "https://api.anthropic.com/v1/messages",
        _anthropic_ok_json,
        "msg_ant_1",
        TokenUsage(
            input_tokens=100,
            output_tokens=25,
            cached_input_tokens=40,
            total_tokens=125,
            estimated_cost_usd=Decimal("0.000567"),
            pricing_version="2026-12-09",
        ),
    ),
    (
        "google",
        "gemini-2.5-flash",
        "https://generativelanguage.googleapis.com/v1/models/gemini-2.5-flash:generateContent",
        _google_ok_json,
        "resp_gem_1",
        TokenUsage(
            input_tokens=100,
            output_tokens=25,
            cached_input_tokens=20,
            total_tokens=125,
            estimated_cost_usd=Decimal("0.000088"),
            pricing_version="2026-12-09",
        ),
    ),
]


@pytest.mark.parametrize(
    ("provider", "model", "url", "payload_fn", "expected_req_id", "expected_usage"),
    _EXPECTED_PROVIDER_CASES,
)
@pytest.mark.parametrize("image_mime", ["image/png", "image/jpeg"])
def test_all_four_providers_sync_and_multimodal(
    provider: ProviderName,
    model: str,
    url: str,
    payload_fn: object,
    expected_req_id: str,
    expected_usage: TokenUsage,
    image_mime: str,
) -> None:
    settings = _make_settings()
    req = _make_request(provider, model, with_image=True, image_mime=image_mime)
    with respx.mock as mock:
        route = mock.post(url).mock(return_value=httpx.Response(200, json=payload_fn()))  # type: ignore[operator]
        with httpx.Client() as client:
            resp = call_structured(req, settings=settings, http_client=client)

    assert resp.parsed == _ExtractionReply(answer="ok", confidence=9)
    assert resp.raw_text == '{"answer": "ok", "confidence": 9}'
    assert resp.provider == provider
    assert resp.model == model
    assert resp.provider_request_id == expected_req_id
    assert resp.usage == expected_usage
    assert resp.attempts == 1
    assert resp.latency_ms >= 0
    assert len(resp.prompt_sha256) == 64
    assert resp.prompt_sha256 == compute_prompt_sha256(req)
    assert len(route.calls) == 1

    sent = json.loads(route.calls[0].request.content)
    expected_b64 = _JPEG_B64 if image_mime == "image/jpeg" else _PNG_B64
    if provider == "openai":
        assert sent["text"]["format"]["type"] == "json_schema"
        assert sent["input"][1]["content"][1]["type"] == "input_image"
        assert (
            sent["input"][1]["content"][1]["image_url"]
            == f"data:{image_mime};base64,{expected_b64}"
        )
    elif provider == "openai_compatible":
        assert sent["response_format"]["type"] == "json_schema"
        assert sent["messages"][1]["content"][1]["type"] == "image_url"
        assert (
            sent["messages"][1]["content"][1]["image_url"]["url"]
            == f"data:{image_mime};base64,{expected_b64}"
        )
    elif provider == "anthropic":
        assert sent["output_config"]["format"]["type"] == "json_schema"
        assert sent["system"] == "Return JSON only."
        assert sent["messages"][0]["content"][1]["type"] == "image"
        assert sent["messages"][0]["content"][1]["source"]["media_type"] == image_mime
        assert sent["messages"][0]["content"][1]["source"]["data"] == expected_b64
    elif provider == "google":
        assert sent["systemInstruction"]["parts"][0]["text"] == "Return JSON only."
        assert sent["generationConfig"]["responseMimeType"] == "application/json"
        assert "responseJsonSchema" in sent["generationConfig"]
        inline_data = sent["contents"][0]["parts"][1]["inlineData"]
        assert (inline_data.get("mimeType") or inline_data.get("mime_type")) == image_mime


@pytest.mark.parametrize(
    ("provider", "model", "url", "payload_fn", "expected_req_id", "expected_usage"),
    _EXPECTED_PROVIDER_CASES,
)
def test_all_four_providers_async_identical_prompt_hash(
    provider: ProviderName,
    model: str,
    url: str,
    payload_fn: object,
    expected_req_id: str,
    expected_usage: TokenUsage,
) -> None:
    async def _run() -> None:
        settings = _make_settings()
        req = _make_request(provider, model, with_image=True)
        with respx.mock as mock:
            route = mock.post(url).mock(return_value=httpx.Response(200, json=payload_fn()))  # type: ignore[operator]
            async with httpx.AsyncClient() as client:
                resp = await acall_structured(req, settings=settings, http_client=client)

        assert resp.parsed == _ExtractionReply(answer="ok", confidence=9)
        assert resp.raw_text == '{"answer": "ok", "confidence": 9}'
        assert resp.provider == provider
        assert resp.model == model
        assert resp.provider_request_id == expected_req_id
        assert resp.usage == expected_usage
        assert resp.attempts == 1
        assert resp.latency_ms >= 0
        assert resp.prompt_sha256 == compute_prompt_sha256(req)
        assert len(route.calls) == 1

    asyncio.run(_run())


def test_identical_request_fixture_yields_identical_prompt_sha256_across_providers() -> None:
    hashes = {
        compute_prompt_sha256(_make_request(provider, model, with_image=True))
        for provider, model, *_ in _EXPECTED_PROVIDER_CASES
    }
    assert len(hashes) == 1


def test_openai_compatible_json_object_fallback_and_custom_base_url() -> None:
    settings = _make_settings(
        llm_api_key=SecretStr("custom-api-key"),
        llm_base_url="https://custom.llm.example/v1",
        llm_model="compat-model-custom",
    )
    req = _make_request("openai_compatible", "")
    with respx.mock as mock:
        route = mock.post("https://custom.llm.example/v1/chat/completions").mock(
            side_effect=[
                httpx.Response(
                    400, json={"error": {"message": "response_format json_schema unsupported"}}
                ),
                httpx.Response(200, json=_compat_ok_json()),
            ]
        )
        with httpx.Client() as client:
            resp = call_structured(req, settings=settings, http_client=client)

    assert resp.parsed == _ExtractionReply(answer="ok", confidence=9)
    assert resp.model == "compat-model-custom"
    assert resp.attempts == 1
    assert len(route.calls) == 2
    first_body = json.loads(route.calls[0].request.content)
    second_body = json.loads(route.calls[1].request.content)
    assert first_body["response_format"]["type"] == "json_schema"
    assert second_body["response_format"] == {"type": "json_object"}
    assert route.calls[0].request.headers["authorization"] == "Bearer custom-api-key"


def test_openai_compatible_async_json_object_fallback_and_invalid_json_raises_schema_error() -> (
    None
):
    async def _run() -> None:
        settings = _make_settings(json_repair_retry=False)
        req = _make_request("openai_compatible", "compat-model-v1", max_retries=2)
        with respx.mock as mock:
            route = mock.post("https://llm.example.test/v1/chat/completions").mock(
                side_effect=[
                    httpx.Response(
                        400, json={"error": {"message": "response_format json_schema unsupported"}}
                    ),
                    httpx.Response(200, json=_compat_ok_json()),
                ]
            )
            async with httpx.AsyncClient() as client:
                resp = await acall_structured(req, settings=settings, http_client=client)
        assert resp.parsed == _ExtractionReply(answer="ok", confidence=9)
        assert len(route.calls) == 2

        llm_drivers.reset_compat_format_memory()
        bad_compat = _compat_ok_json()
        bad_compat["choices"] = [
            {
                "index": 0,
                "finish_reason": "stop",
                "message": {"role": "assistant", "content": '{"answer": "ok"}'},
            }
        ]
        with respx.mock as mock:
            bad_route = mock.post("https://llm.example.test/v1/chat/completions").mock(
                side_effect=[
                    httpx.Response(
                        400, json={"error": {"message": "response_format json_schema unsupported"}}
                    ),
                    httpx.Response(200, json=bad_compat),
                ]
            )
            async with httpx.AsyncClient() as client:
                with pytest.raises(SchemaValidationError) as exc_info:
                    await acall_structured(req, settings=settings, http_client=client)
        assert exc_info.value.retryable is False
        assert len(bad_route.calls) == 2

    asyncio.run(_run())


def test_openai_compatible_rejects_recursive_schema_and_empty_model_before_http() -> None:
    settings = _make_settings(llm_model="")
    req_empty_model = _make_request("openai_compatible", "")
    with respx.mock(assert_all_called=False) as mock:
        route = mock.post("https://llm.example.test/v1/chat/completions").mock(
            return_value=httpx.Response(200, json=_compat_ok_json())
        )
        with httpx.Client() as client, pytest.raises(ValueError, match="LLM_MODEL"):
            call_structured(req_empty_model, settings=settings, http_client=client)
    assert len(route.calls) == 0

    req_recursive = LLMRequest[_RecursiveSchema](
        provider="openai_compatible",
        model="compat-model-v1",
        messages=[Message(role="user", content="nested")],
        response_schema=_RecursiveSchema,
        caller_service="llm-adapter",
        run_id=uuid4(),
    )
    with respx.mock(assert_all_called=False) as mock:
        route = mock.post("https://llm.example.test/v1/chat/completions").mock(
            return_value=httpx.Response(200, json=_compat_ok_json())
        )
        with httpx.Client() as client, pytest.raises(ValueError, match="recursive"):
            call_structured(req_recursive, settings=settings, http_client=client)
    assert len(route.calls) == 0


def test_rate_limit_retries_honoring_numeric_and_http_date_retry_after(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    sleeps: list[float] = []
    monkeypatch.setattr("tenacity.nap.time.sleep", sleeps.append)

    settings = _make_settings()
    req = _make_request("openai", "gpt-4o", max_retries=2)
    with respx.mock as mock:
        route = mock.post("https://api.openai.com/v1/responses").mock(
            side_effect=[
                httpx.Response(
                    429, headers={"Retry-After": "1.25"}, json={"error": {"message": "slow down"}}
                ),
                httpx.Response(200, json=_openai_ok_json()),
            ]
        )
        with httpx.Client() as client:
            resp = call_structured(req, settings=settings, http_client=client)

    assert resp.attempts == 2
    assert len(route.calls) == 2
    assert sleeps == [1.25]

    sleeps.clear()
    future_date = format_datetime(datetime.now(UTC) + timedelta(seconds=10), usegmt=True)
    with respx.mock as mock:
        route = mock.post("https://api.openai.com/v1/responses").mock(
            side_effect=[
                httpx.Response(
                    429, headers={"Retry-After": future_date}, json={"error": {"message": "429"}}
                ),
                httpx.Response(200, json=_openai_ok_json()),
            ]
        )
        with httpx.Client() as client:
            resp_date = call_structured(req, settings=settings, http_client=client)

    assert resp_date.attempts == 2
    assert len(sleeps) == 1
    assert 4.0 <= sleeps[0] <= 12.0


def test_rate_limit_without_retry_after_uses_bounded_exponential_jitter(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    sleeps: list[float] = []
    monkeypatch.setattr("tenacity.nap.time.sleep", sleeps.append)

    settings = _make_settings()
    req = _make_request("openai_compatible", "compat-model-v1", max_retries=2)
    with respx.mock as mock:
        route = mock.post("https://llm.example.test/v1/chat/completions").mock(
            side_effect=[
                httpx.Response(429, json={"error": {"message": "429-1"}}),
                httpx.Response(429, json={"error": {"message": "429-2"}}),
                httpx.Response(200, json=_compat_ok_json()),
            ]
        )
        with httpx.Client() as client:
            resp = call_structured(req, settings=settings, http_client=client)

    assert resp.attempts == 3
    assert len(route.calls) == 3
    assert len(sleeps) == 2
    assert 0.0 <= sleeps[0] <= 1.5
    assert 0.0 <= sleeps[1] <= 3.0


def test_rate_limit_exhaustion_raises_rate_limit_error_sync_and_async(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr("tenacity.nap.time.sleep", lambda _: None)
    settings = _make_settings()
    req = _make_request("anthropic", "claude-sonnet-4-5", max_retries=2)
    with respx.mock as mock:
        route = mock.post("https://api.anthropic.com/v1/messages").mock(
            return_value=httpx.Response(
                429, headers={"Retry-After": "0.5"}, json={"error": {"message": "429"}}
            )
        )
        with httpx.Client() as client, pytest.raises(RateLimitError) as exc_info:
            call_structured(req, settings=settings, http_client=client)
    assert exc_info.value.retryable is True
    assert exc_info.value.retry_after_s == 0.5
    assert len(route.calls) == 3

    async def _fake_sleep(_: float) -> None:
        return None

    monkeypatch.setattr(asyncio, "sleep", _fake_sleep)

    async def _run_async() -> None:
        with respx.mock as mock:
            async_route = mock.post("https://api.anthropic.com/v1/messages").mock(
                return_value=httpx.Response(
                    429, headers={"Retry-After": "0.25"}, json={"error": {"message": "429"}}
                )
            )
            async with httpx.AsyncClient() as client:
                with pytest.raises(RateLimitError) as async_exc:
                    await acall_structured(req, settings=settings, http_client=client)
        assert async_exc.value.retry_after_s == 0.25
        assert len(async_route.calls) == 3

    asyncio.run(_run_async())


def test_5xx_retry_recovery_and_exhaustion_and_empty_choices(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr("tenacity.nap.time.sleep", lambda _: None)
    settings = _make_settings()

    req_oai = _make_request("openai", "gpt-4o", max_retries=2)
    with respx.mock as mock:
        route = mock.post("https://api.openai.com/v1/responses").mock(
            side_effect=[
                httpx.Response(503, json={"error": {"message": "unavailable"}}),
                httpx.Response(502, json={"error": {"message": "bad gateway"}}),
                httpx.Response(200, json=_openai_ok_json()),
            ]
        )
        with httpx.Client() as client:
            resp = call_structured(req_oai, settings=settings, http_client=client)
    assert resp.attempts == 3
    assert len(route.calls) == 3

    with respx.mock as mock:
        exhaust_route = mock.post("https://api.openai.com/v1/responses").mock(
            return_value=httpx.Response(500, json={"error": {"message": "server error"}})
        )
        with httpx.Client() as client, pytest.raises(ProviderHTTPError) as exc_info:
            call_structured(req_oai, settings=settings, http_client=client)
    assert exc_info.value.status_code == 500
    assert exc_info.value.retryable is True
    assert len(exhaust_route.calls) == 3

    empty_compat = {
        "id": "chat_empty",
        "object": "chat.completion",
        "created": 1700000000,
        "model": "compat-model-v1",
        "choices": [],
        "usage": {"prompt_tokens": 10, "completion_tokens": 0, "total_tokens": 10},
    }
    req_compat = _make_request("openai_compatible", "compat-model-v1", max_retries=1)
    with respx.mock as mock:
        compat_route = mock.post("https://llm.example.test/v1/chat/completions").mock(
            side_effect=[
                httpx.Response(200, json=empty_compat),
                httpx.Response(200, json=_compat_ok_json()),
            ]
        )
        with httpx.Client() as client:
            compat_resp = call_structured(req_compat, settings=settings, http_client=client)
    assert compat_resp.attempts == 2
    assert len(compat_route.calls) == 2


@pytest.mark.parametrize("status_code", [400, 401, 403, 404, 422])
def test_non_retryable_4xx_fails_without_retry(status_code: int) -> None:
    settings = _make_settings()
    req = _make_request("openai", "gpt-4o", max_retries=3)
    with respx.mock as mock:
        route = mock.post("https://api.openai.com/v1/responses").mock(
            return_value=httpx.Response(status_code, json={"error": {"message": "client error"}})
        )
        with httpx.Client() as client, pytest.raises(ProviderHTTPError) as exc_info:
            call_structured(req, settings=settings, http_client=client)
    assert exc_info.value.status_code == status_code
    assert exc_info.value.retryable is False
    assert len(route.calls) == 1


def test_timeout_retries_recovery_and_exhaustion_sync_and_async(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr("tenacity.nap.time.sleep", lambda _: None)
    settings = _make_settings()
    google_url = (
        "https://generativelanguage.googleapis.com/v1/models/gemini-2.5-flash:generateContent"
    )

    req = _make_request("google", "gemini-2.5-flash", max_retries=2)
    with respx.mock as mock:
        recover_route = mock.post(google_url).mock(
            side_effect=[
                httpx.ReadTimeout("timed out once"),
                httpx.Response(200, json=_google_ok_json()),
            ]
        )
        with httpx.Client() as client:
            resp = call_structured(req, settings=settings, http_client=client)
    assert resp.attempts == 2
    assert len(recover_route.calls) == 2

    with respx.mock as mock:
        route = mock.post(google_url).mock(side_effect=httpx.ReadTimeout("timed out"))
        with httpx.Client() as client, pytest.raises(ProviderTimeoutError) as exc_info:
            call_structured(req, settings=settings, http_client=client)
    assert exc_info.value.retryable is True
    assert len(route.calls) == 3

    async def _fake_sleep(_: float) -> None:
        return None

    monkeypatch.setattr(asyncio, "sleep", _fake_sleep)

    async def _run_async() -> None:
        with respx.mock as mock:
            async_route = mock.post(google_url).mock(side_effect=httpx.ReadTimeout("async timeout"))
            async with httpx.AsyncClient() as client:
                with pytest.raises(ProviderTimeoutError):
                    await acall_structured(req, settings=settings, http_client=client)
        assert len(async_route.calls) == 3

    asyncio.run(_run_async())


@pytest.mark.parametrize(
    ("provider", "model", "url", "refusal_body"),
    [
        (
            "openai",
            "gpt-4o",
            "https://api.openai.com/v1/responses",
            {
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
                        "content": [{"type": "refusal", "refusal": "Policy violation"}],
                    }
                ],
                "usage": {"input_tokens": 10, "output_tokens": 2, "total_tokens": 12},
            },
        ),
        (
            "openai",
            "gpt-4o",
            "https://api.openai.com/v1/responses",
            {
                "id": "resp_ref_cf",
                "object": "response",
                "created_at": 1700000000,
                "status": "incomplete",
                "incomplete_details": {"reason": "content_filter"},
                "model": "gpt-4o",
                "output": [],
                "usage": {"input_tokens": 10, "output_tokens": 0, "total_tokens": 10},
            },
        ),
        (
            "openai_compatible",
            "compat-model-v1",
            "https://llm.example.test/v1/chat/completions",
            {
                "id": "chat_ref",
                "object": "chat.completion",
                "created": 1700000000,
                "model": "compat-model-v1",
                "choices": [
                    {
                        "index": 0,
                        "finish_reason": "content_filter",
                        "message": {"role": "assistant", "content": None},
                    }
                ],
                "usage": {"prompt_tokens": 10, "completion_tokens": 0, "total_tokens": 10},
            },
        ),
        (
            "openai_compatible",
            "compat-model-v1",
            "https://llm.example.test/v1/chat/completions",
            {
                "id": "chat_ref_msg",
                "object": "chat.completion",
                "created": 1700000000,
                "model": "compat-model-v1",
                "choices": [
                    {
                        "index": 0,
                        "finish_reason": "stop",
                        "message": {
                            "role": "assistant",
                            "content": None,
                            "refusal": "Refused by policy",
                        },
                    }
                ],
                "usage": {"prompt_tokens": 10, "completion_tokens": 0, "total_tokens": 10},
            },
        ),
        (
            "anthropic",
            "claude-sonnet-4-5",
            "https://api.anthropic.com/v1/messages",
            {
                "id": "msg_ref",
                "type": "message",
                "role": "assistant",
                "model": "claude-sonnet-4-5",
                "content": [{"type": "text", "text": "Cannot fulfill"}],
                "stop_reason": "refusal",
                "stop_sequence": None,
                "usage": {"input_tokens": 10, "output_tokens": 3},
            },
        ),
        (
            "google",
            "gemini-2.5-flash",
            "https://generativelanguage.googleapis.com/v1/models/gemini-2.5-flash:generateContent",
            {
                "responseId": "resp_g_ref",
                "candidates": [
                    {"content": {"role": "model", "parts": []}, "finishReason": "SAFETY"}
                ],
                "usageMetadata": {
                    "promptTokenCount": 10,
                    "candidatesTokenCount": 0,
                    "totalTokenCount": 10,
                },
            },
        ),
        (
            "google",
            "gemini-2.5-flash",
            "https://generativelanguage.googleapis.com/v1/models/gemini-2.5-flash:generateContent",
            {
                "responseId": "resp_g_block",
                "promptFeedback": {"blockReason": "SAFETY"},
                "usageMetadata": {
                    "promptTokenCount": 10,
                    "candidatesTokenCount": 0,
                    "totalTokenCount": 10,
                },
            },
        ),
    ],
)
def test_provider_refusal_never_retries(
    provider: ProviderName,
    model: str,
    url: str,
    refusal_body: dict[str, object],
) -> None:
    settings = _make_settings()
    req = _make_request(provider, model, max_retries=3)
    with respx.mock as mock:
        route = mock.post(url).mock(return_value=httpx.Response(200, json=refusal_body))
        with httpx.Client() as client, pytest.raises(ProviderRefusalError) as exc_info:
            call_structured(req, settings=settings, http_client=client)
    assert exc_info.value.retryable is False
    assert len(route.calls) == 1

    async def _run_async() -> None:
        with respx.mock as mock:
            async_route = mock.post(url).mock(return_value=httpx.Response(200, json=refusal_body))
            async with httpx.AsyncClient() as client:
                with pytest.raises(ProviderRefusalError):
                    await acall_structured(req, settings=settings, http_client=client)
        assert len(async_route.calls) == 1

    asyncio.run(_run_async())


@pytest.mark.parametrize(
    "bad_raw_text",
    [
        "{not valid json",
        '{"answer": 123}',
        '```json\n{"answer": "ok", "confidence": 9}\n```',
        "",
    ],
)
def test_invalid_json_or_schema_mismatch_raises_without_silent_repair(
    bad_raw_text: str,
) -> None:
    settings = _make_settings()
    req = _make_request("openai", "gpt-4o", max_retries=3)
    bad_payload = _openai_ok_json()
    bad_payload["output"] = [
        {
            "id": "msg_bad",
            "type": "message",
            "status": "completed",
            "role": "assistant",
            "content": [{"type": "output_text", "text": bad_raw_text, "annotations": []}],
        }
    ]
    with respx.mock as mock:
        route = mock.post("https://api.openai.com/v1/responses").mock(
            return_value=httpx.Response(200, json=bad_payload)
        )
        with httpx.Client() as client, pytest.raises(SchemaValidationError) as exc_info:
            call_structured(req, settings=settings, http_client=client)
    assert exc_info.value.retryable is False
    assert exc_info.value.raw_text == bad_raw_text
    assert len(route.calls) == 1


@pytest.mark.parametrize("provider", ["openai", "anthropic", "google", "openai_compatible"])
def test_missing_api_key_raised_lazily_sync_and_async(
    isolated_env: None,
    provider: ProviderName,
) -> None:
    expected_env_var = "LLM_API_KEY"
    settings = LLMAdapterSettings(_env_file=None, llm_base_url="https://llm.example.test/v1")
    req = _make_request(provider, "some-model")

    with pytest.raises(MissingApiKeyError) as exc_info:
        call_structured(req, settings=settings)
    assert exc_info.value.env_var == expected_env_var
    assert expected_env_var in str(exc_info.value)
    assert exc_info.value.retryable is False

    async def _run_async() -> None:
        with pytest.raises(MissingApiKeyError) as async_exc:
            await acall_structured(req, settings=settings)
        assert async_exc.value.env_var == expected_env_var

    asyncio.run(_run_async())


def test_google_httpx2_timeout_and_transport_mapped_and_retried_without_injected_client(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr("tenacity.nap.time.sleep", lambda _: None)
    settings = _make_settings()
    req = _make_request("google", "gemini-2.5-flash", max_retries=2)
    calls = 0

    def _flaky_generate(self: object, **kwargs: Any) -> object:
        nonlocal calls
        calls += 1
        if calls == 1:
            raise httpx2.TimeoutException("httpx2 timeout")
        if calls == 2:
            raise httpx2.TransportError("httpx2 transport")
        from google.genai import types as genai_types

        return genai_types.GenerateContentResponse.model_validate(_google_ok_json())

    monkeypatch.setattr("google.genai.models.Models.generate_content", _flaky_generate)
    resp = call_structured(req, settings=settings)
    assert resp.attempts == 3
    assert resp.parsed == _ExtractionReply(answer="ok", confidence=9)


def test_bridge_forwards_timeout_and_default_client_disables_redirects(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    captured_timeouts: list[object] = []

    class _InspectClient(httpx.Client):
        def request(self, *args: Any, **kwargs: Any) -> httpx.Response:
            captured_timeouts.append(kwargs.get("timeout"))
            return super().request(*args, **kwargs)

    settings = _make_settings()
    req = _make_request("openai", "gpt-4o", max_retries=0).model_copy(update={"timeout_s": 17.5})
    with respx.mock as mock:
        mock.post("https://api.openai.com/v1/responses").mock(
            return_value=httpx.Response(200, json=_openai_ok_json())
        )
        with _InspectClient() as client:
            call_structured(req, settings=settings, http_client=client)

    assert len(captured_timeouts) == 1
    assert isinstance(captured_timeouts[0], httpx.Timeout)
    assert captured_timeouts[0].read == 17.5

    captured_follow_redirects: list[bool] = []
    orig_acquire = llm_drivers._acquire_sync_http_client

    def _spy_acquire(client: httpx.Client | None, timeout_s: float) -> tuple[httpx.Client, bool]:
        acquired, owned = orig_acquire(client, timeout_s)
        captured_follow_redirects.append(acquired.follow_redirects)
        return acquired, owned

    monkeypatch.setattr("llm_adapter.drivers._acquire_sync_http_client", _spy_acquire)
    with respx.mock as mock:
        mock.post("https://api.openai.com/v1/responses").mock(
            return_value=httpx.Response(200, json=_openai_ok_json())
        )
        call_structured(req, settings=settings)
    assert captured_follow_redirects == [False]


def test_openai_compatible_requires_a_base_url_before_http() -> None:
    settings = _make_settings(llm_base_url="")
    req = _make_request("openai_compatible", "compat-model-v1")
    with (
        respx.mock(assert_all_called=False),
        httpx.Client() as client,
        pytest.raises(ValueError, match="LLM_BASE_URL"),
    ):
        call_structured(req, settings=settings, http_client=client)
