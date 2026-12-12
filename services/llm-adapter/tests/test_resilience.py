import asyncio
import json
import random
from collections.abc import Iterator
from typing import Any
from uuid import UUID

import httpx
import psycopg
import pytest
import respx
from google.genai import errors as genai_errors
from google.genai import types as genai_types
from pydantic import BaseModel, SecretStr

from llm_adapter import (
    LLMAdapterSettings,
    LLMRequest,
    Message,
    ProviderHTTPError,
    ProviderTimeoutError,
    ProviderUnavailableError,
    RateLimitError,
    SchemaValidationError,
    TruncatedOutputError,
    acall_structured,
    call_structured,
    pacing,
)
from llm_adapter import call_log as call_log_mod
from llm_adapter import client as client_mod
from llm_adapter import drivers as drivers_mod
from llm_adapter.breaker import check_breaker, reset_failure_streaks
from llm_adapter.call_log import CallLogRecord
from llm_adapter.drivers import RawProviderResult

_URL = "https://llm.example.test/v1/chat/completions"
_RUN_ID = UUID("11111111-2222-3333-4444-555555555555")
_GOOD = '{"answer": "ok", "confidence": 9}'


class _Reply(BaseModel):
    answer: str
    confidence: int


class _FakeClock:
    def __init__(self) -> None:
        self.now = 1000.0
        self.sleeps: list[float] = []

    def monotonic(self) -> float:
        return self.now

    def sleep(self, seconds: float) -> None:
        self.sleeps.append(seconds)
        self.now += seconds

    async def asleep(self, seconds: float) -> None:
        self.sleep(seconds)


@pytest.fixture
def clock() -> Iterator[_FakeClock]:
    fake = _FakeClock()
    pacing.set_clock(fake)
    pacing.set_jitter_source(random.Random(3))
    yield fake
    pacing.set_clock(None)
    pacing.set_jitter_source(None)


def _settings(**overrides: object) -> LLMAdapterSettings:
    values: dict[str, object] = {
        "env": "ci",
        "database_url": None,
        "llm_api_key": SecretStr("compat-test-key"),
        "llm_base_url": "https://llm.example.test/v1",
        "llm_model": "compat-test",
    }
    values.update(overrides)
    return LLMAdapterSettings(**values)  # type: ignore[arg-type]


def _request(
    provider: str = "openai_compatible", model: str = "compat-test", max_retries: int = 0
) -> LLMRequest[_Reply]:
    return LLMRequest[_Reply](
        provider=provider,  # type: ignore[arg-type]
        model=model,
        messages=[Message(role="system", content="Extract."), Message(role="user", content="go")],
        response_schema=_Reply,
        max_retries=max_retries,
        caller_service="llm-adapter",
        run_id=_RUN_ID,
        idempotency_key="resilience:1",
    )


def _chat(content: str, *, finish: str = "stop") -> dict[str, Any]:
    return {
        "id": "chat_1",
        "object": "chat.completion",
        "created": 1700000000,
        "model": "compat-test",
        "choices": [
            {
                "index": 0,
                "finish_reason": finish,
                "message": {"role": "assistant", "content": content},
            }
        ],
        "usage": {"prompt_tokens": 10, "completion_tokens": 5, "total_tokens": 15},
    }


def _raw() -> RawProviderResult:
    return RawProviderResult(
        raw_text=_GOOD,
        provider_request_id="r",
        input_tokens=1,
        output_tokens=1,
        cached_input_tokens=0,
        total_tokens=2,
        model="compat-test",
    )


def _script(monkeypatch: pytest.MonkeyPatch, outcomes: list[Exception | None]) -> list[int]:
    calls: list[int] = []

    def fake(*_: Any, **__: Any) -> RawProviderResult:
        calls.append(len(calls))
        outcome = outcomes[min(len(calls) - 1, len(outcomes) - 1)]
        if outcome is not None:
            raise outcome
        return _raw()

    async def afake(*a: Any, **k: Any) -> RawProviderResult:
        return fake(*a, **k)

    monkeypatch.setattr(client_mod, "dispatch_sync", fake)
    monkeypatch.setattr(client_mod, "dispatch_async", afake)
    return calls


# --- circuit breaker -----------------------------------------------------------------------


def test_breaker_opens_after_three_exhausted_failures_then_fails_fast(
    monkeypatch: pytest.MonkeyPatch, clock: _FakeClock
) -> None:
    calls = _script(monkeypatch, [ProviderHTTPError("boom", status_code=503, retryable=True)])
    for _ in range(3):
        with pytest.raises(ProviderHTTPError):
            call_structured(_request(), settings=_settings())
    assert len(calls) == 3

    with pytest.raises(ProviderUnavailableError) as info:
        call_structured(_request(), settings=_settings())
    assert info.value.retryable is False
    assert len(calls) == 3  # no new provider call while open

    with pytest.raises(ProviderUnavailableError):
        asyncio.run(acall_structured(_request(), settings=_settings()))
    assert len(calls) == 3


def test_breaker_is_keyed_by_provider_and_model(
    monkeypatch: pytest.MonkeyPatch, clock: _FakeClock
) -> None:
    calls = _script(monkeypatch, [ProviderHTTPError("boom", status_code=503, retryable=True)])
    for _ in range(3):
        with pytest.raises(ProviderHTTPError):
            call_structured(_request(model="compat-a"), settings=_settings())
    with pytest.raises(ProviderUnavailableError):
        check_breaker("openai_compatible", "compat-a")
    check_breaker("openai_compatible", "compat-b")
    with pytest.raises(ProviderHTTPError):
        call_structured(_request(model="compat-b"), settings=_settings())
    assert len(calls) == 4


def test_breaker_closes_after_cooldown_and_success(
    monkeypatch: pytest.MonkeyPatch, clock: _FakeClock
) -> None:
    calls = _script(
        monkeypatch,
        [ProviderHTTPError("boom", status_code=503, retryable=True)] * 3 + [None],
    )
    settings = _settings(breaker_cooldown_s=60.0)
    for _ in range(3):
        with pytest.raises(ProviderHTTPError):
            call_structured(_request(), settings=settings)
    with pytest.raises(ProviderUnavailableError):
        call_structured(_request(), settings=settings)
    clock.now += 61.0
    assert call_structured(_request(), settings=settings).parsed.answer == "ok"
    assert len(calls) == 4
    check_breaker("openai_compatible", "compat-test")


def test_non_retryable_and_successful_calls_do_not_trip_the_breaker(
    monkeypatch: pytest.MonkeyPatch, clock: _FakeClock
) -> None:
    _script(monkeypatch, [ProviderHTTPError("bad", status_code=400, retryable=False)])
    for _ in range(5):
        with pytest.raises(ProviderHTTPError):
            call_structured(_request(), settings=_settings())
    check_breaker("openai_compatible", "compat-test")


def test_timeouts_do_not_trip_the_breaker(
    monkeypatch: pytest.MonkeyPatch, clock: _FakeClock
) -> None:
    calls = _script(monkeypatch, [ProviderTimeoutError("slow document")])
    for _ in range(6):
        with pytest.raises(ProviderTimeoutError):
            call_structured(_request(), settings=_settings())
    check_breaker("openai_compatible", "compat-test")
    assert len(calls) == 6


def test_rate_limits_count_toward_the_breaker(
    monkeypatch: pytest.MonkeyPatch, clock: _FakeClock
) -> None:
    calls = _script(monkeypatch, [RateLimitError("429")])
    for _ in range(3):
        with pytest.raises(RateLimitError):
            call_structured(_request(), settings=_settings())
    with pytest.raises(ProviderUnavailableError):
        call_structured(_request(), settings=_settings())
    assert len(calls) == 3


def test_failure_streak_resets_at_a_document_boundary_but_open_breakers_stay_open(
    monkeypatch: pytest.MonkeyPatch, clock: _FakeClock
) -> None:
    _script(monkeypatch, [ProviderHTTPError("boom", status_code=503, retryable=True)])
    for _ in range(2):
        with pytest.raises(ProviderHTTPError):
            call_structured(_request(), settings=_settings())
    reset_failure_streaks()
    with pytest.raises(ProviderHTTPError):  # streak restarted: this is failure 1, not 3
        call_structured(_request(), settings=_settings())
    check_breaker("openai_compatible", "compat-test")
    for _ in range(2):
        with pytest.raises(ProviderHTTPError):
            call_structured(_request(), settings=_settings())
    reset_failure_streaks()
    with pytest.raises(ProviderUnavailableError):
        check_breaker("openai_compatible", "compat-test")


def test_gemini_per_day_quota_is_non_retryable_and_opens_breaker(
    monkeypatch: pytest.MonkeyPatch, clock: _FakeClock
) -> None:
    body = {
        "error": {
            "code": 429,
            "status": "RESOURCE_EXHAUSTED",
            "message": "You exceeded your current quota",
            "details": [
                {
                    "@type": "type.googleapis.com/google.rpc.QuotaFailure",
                    "violations": [
                        {
                            "quotaMetric": "generativelanguage.googleapis.com/generate_content",
                            "quotaId": "GenerateRequestsPerDayPerProjectPerModel-FreeTier",
                        }
                    ],
                }
            ],
        }
    }
    with pytest.raises(ProviderUnavailableError) as info:
        drivers_mod._raise_mapped_google_error(genai_errors.ClientError(429, body), _settings())
    assert info.value.retryable is False

    per_minute = {"error": {"code": 429, "message": "slow down", "details": []}}
    with pytest.raises(RateLimitError):
        drivers_mod._raise_mapped_google_error(
            genai_errors.ClientError(429, per_minute), _settings()
        )

    calls = _script(monkeypatch, [ProviderUnavailableError("daily quota", provider="x")])
    with pytest.raises(ProviderUnavailableError):
        call_structured(_request(), settings=_settings())
    with pytest.raises(ProviderUnavailableError):
        call_structured(_request(), settings=_settings())
    assert len(calls) == 1  # opened immediately, second call never reached the provider


# --- repair --------------------------------------------------------------------------------


def test_rate_limited_repair_does_not_replay_the_first_call(clock: _FakeClock) -> None:
    with respx.mock as mock:
        route = mock.post(_URL).mock(
            side_effect=[
                httpx.Response(200, json=_chat('{"answer": "ok"}')),
                httpx.Response(429, json={"error": {"message": "slow down"}}),
                httpx.Response(200, json=_chat(_GOOD)),
            ]
        )
        with httpx.Client() as client:
            response = call_structured(
                _request(max_retries=3), settings=_settings(), http_client=client
            )
    assert response.parsed == _Reply(answer="ok", confidence=9)
    bodies = [json.loads(c.request.content) for c in route.calls]
    assert len(bodies) == 3
    # call 1 is the original; calls 2 and 3 are both repair prompts (assistant echo present)
    assert [len(b["messages"]) for b in bodies] == [2, 4, 4]


def test_repair_that_keeps_failing_raises_the_original_schema_error(
    clock: _FakeClock,
) -> None:
    with respx.mock as mock:
        route = mock.post(_URL).mock(
            side_effect=[
                httpx.Response(200, json=_chat('{"answer": "ok"}')),
                httpx.Response(503, json={"error": {"message": "down"}}),
                httpx.Response(503, json={"error": {"message": "down"}}),
                httpx.Response(503, json={"error": {"message": "down"}}),
            ]
        )
        with httpx.Client() as client, pytest.raises(SchemaValidationError) as info:
            call_structured(_request(max_retries=3), settings=_settings(), http_client=client)
    assert "confidence" in info.value.validation_detail
    assert len(route.calls) == 4  # 1 original + 3 bounded repair tries, never a second original


def test_repair_attempts_use_their_own_call_log_numbers(
    monkeypatch: pytest.MonkeyPatch, clock: _FakeClock
) -> None:
    records: list[CallLogRecord] = []
    monkeypatch.setattr(client_mod, "write_call_log", lambda rec, _s: records.append(rec))
    with respx.mock as mock:
        mock.post(_URL).mock(
            side_effect=[
                httpx.Response(200, json=_chat('{"answer": "ok"}')),
                httpx.Response(429, json={"error": {"message": "slow"}}),
                httpx.Response(200, json=_chat(_GOOD)),
            ]
        )
        with httpx.Client() as client:
            call_structured(_request(max_retries=3), settings=_settings(), http_client=client)
    attempts = [r.attempt for r in records]
    assert len(attempts) == len(set(attempts))
    assert attempts[0] == 1
    assert all(a >= 1000 for a in attempts[1:])
    # a first-call attempt number can never reach the repair range
    assert client_mod._repair_attempt_number(1) == 1001
    assert client_mod._repair_attempt_number(9) >= 1000


# --- truncation ----------------------------------------------------------------------------


def test_chat_finish_reason_length_raises_truncation_and_skips_repair() -> None:
    with respx.mock as mock:
        route = mock.post(_URL).mock(
            return_value=httpx.Response(200, json=_chat('{"answer": "o', finish="length"))
        )
        with httpx.Client() as client, pytest.raises(TruncatedOutputError) as info:
            call_structured(_request(), settings=_settings(), http_client=client)
    assert len(route.calls) == 1
    assert info.value.retryable is False
    assert info.value.output_tokens == 5


def test_gemini_max_tokens_raises_truncation() -> None:
    response = genai_types.GenerateContentResponse(
        candidates=[
            genai_types.Candidate(
                finish_reason=genai_types.FinishReason.MAX_TOKENS,
                content=genai_types.Content(role="model", parts=[genai_types.Part(text='{"a')]),
            )
        ]
    )
    with pytest.raises(TruncatedOutputError):
        drivers_mod._extract_google_result(response, "gemini-x", _settings())


def test_thinking_budget_defaults_to_zero_and_is_configurable() -> None:
    _contents, config = drivers_mod._build_google_request_args(
        _request("google", "gemini-x"), _settings().thinking_budget
    )
    assert config.thinking_config is not None
    assert config.thinking_config.thinking_budget == 0
    _contents, config = drivers_mod._build_google_request_args(_request("google", "g"), None)
    assert config.thinking_config is None


# --- compat fallback -------------------------------------------------------------------------


def test_compat_fallback_acquires_the_limiter_and_remembers_the_working_format(
    clock: _FakeClock,
) -> None:
    settings = _settings(
        structured_output_overrides="openai_compatible=native", requests_per_minute=6
    )
    fmt_error = httpx.Response(400, json={"error": {"message": "bad response_format"}})
    with respx.mock as mock:
        route = mock.post(_URL).mock(
            side_effect=[fmt_error, httpx.Response(200, json=_chat(_GOOD))]
            + [httpx.Response(200, json=_chat(_GOOD))] * 2
        )
        with httpx.Client() as client:
            call_structured(_request(), settings=settings, http_client=client)
            assert len(route.calls) == 2
            # 6 rpm = one slot every 10s; the retry inside the driver had to wait for its slot
            assert sum(clock.sleeps) >= 10.0
            call_structured(_request(), settings=settings, http_client=client)
    # The second call went straight to the remembered json_object format: one request only.
    assert len(route.calls) == 3
    assert json.loads(route.calls[2].request.content)["response_format"] == {"type": "json_object"}


def test_compat_400_not_naming_response_format_is_not_replayed() -> None:
    settings = _settings(structured_output_overrides="openai_compatible=native")
    with respx.mock as mock:
        route = mock.post(_URL).mock(
            return_value=httpx.Response(400, json={"error": {"message": "context too long"}})
        )
        with httpx.Client() as client, pytest.raises(ProviderHTTPError):
            call_structured(_request(), settings=settings, http_client=client)
    assert len(route.calls) == 1


# --- audit log -----------------------------------------------------------------------------


def test_call_log_failure_does_not_discard_the_provider_result(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def broken(_record: CallLogRecord, _settings: LLMAdapterSettings) -> None:
        raise psycopg.OperationalError("db down")

    monkeypatch.setattr(call_log_mod, "_insert_call_log", broken)
    settings = _settings(database_url=SecretStr("postgres://x:y@localhost:1/none"))
    with respx.mock as mock:
        mock.post(_URL).mock(return_value=httpx.Response(200, json=_chat(_GOOD)))
        with httpx.Client() as client:
            response = call_structured(_request(), settings=settings, http_client=client)
    assert response.parsed.answer == "ok"
