import asyncio
import random
from collections.abc import Iterator
from typing import Any
from uuid import uuid4

import pytest
from pydantic import BaseModel

from llm_adapter import (
    LLMAdapterSettings,
    LLMRequest,
    Message,
    ProviderHTTPError,
    RateLimitError,
    acall_structured,
    call_structured,
    pacing,
)
from llm_adapter import client as client_mod
from llm_adapter.drivers import RawProviderResult


class _Reply(BaseModel):
    answer: str


class FakeClock:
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
def clock() -> Iterator[FakeClock]:
    fake = FakeClock()
    pacing.set_clock(fake)
    pacing.set_jitter_source(random.Random(7))
    yield fake
    pacing.set_clock(None)
    pacing.set_jitter_source(None)


def _settings(**kw: Any) -> LLMAdapterSettings:
    return LLMAdapterSettings(
        env="ci",
        database_url=None,
        gemini_api_key="k",
        **kw,  # type: ignore[arg-type]
    )


def _request(max_retries: int = 2) -> LLMRequest[_Reply]:
    return LLMRequest[_Reply](
        provider="google",
        model="gemini-test",
        messages=[Message(role="user", content="hi")],
        response_schema=_Reply,
        caller_service="llm-adapter",
        run_id=uuid4(),
        max_retries=max_retries,
    )


def _raw() -> RawProviderResult:
    return RawProviderResult(
        raw_text='{"answer": "ok"}',
        provider_request_id="r",
        input_tokens=1,
        output_tokens=1,
        cached_input_tokens=0,
        total_tokens=2,
        model="gemini-test",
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


def test_retry_after_hint_is_honoured_exactly(
    monkeypatch: pytest.MonkeyPatch, clock: FakeClock
) -> None:
    calls = _script(monkeypatch, [RateLimitError("429", retry_after_s=34.0), None])
    response = call_structured(_request(), settings=_settings())
    assert response.parsed.answer == "ok"
    assert len(calls) == 2
    assert clock.sleeps == [34.0]


def test_retry_after_hint_is_honoured_async(
    monkeypatch: pytest.MonkeyPatch, clock: FakeClock
) -> None:
    _script(monkeypatch, [RateLimitError("429", retry_after_s=12.5), None])
    asyncio.run(acall_structured(_request(), settings=_settings()))
    assert clock.sleeps == [12.5]


def test_backoff_without_hint_is_exponential_jittered_and_bounded(
    monkeypatch: pytest.MonkeyPatch, clock: FakeClock
) -> None:
    _script(monkeypatch, [RateLimitError("429")] * 3 + [None])
    call_structured(_request(max_retries=3), settings=_settings(retry_backoff_base_s=2.0))
    assert len(clock.sleeps) == 3
    for index, slept in enumerate(clock.sleeps):
        ceiling = min(60.0, 2.0 * 2**index)
        assert ceiling / 2 <= slept <= ceiling


def test_rate_limits_get_extra_retries_but_total_wait_is_bounded(
    monkeypatch: pytest.MonkeyPatch, clock: FakeClock
) -> None:
    calls = _script(monkeypatch, [RateLimitError("429", retry_after_s=40.0)])
    with pytest.raises(RateLimitError):
        call_structured(
            _request(max_retries=1),
            settings=_settings(rate_limit_max_retries=10, retry_max_total_wait_s=100.0),
        )
    # 40s + 40s fit the 100s budget, a third 40s wait does not.
    assert len(calls) == 3
    assert sum(clock.sleeps) == 80.0


def test_rate_limit_retries_beyond_request_budget_until_success(
    monkeypatch: pytest.MonkeyPatch, clock: FakeClock
) -> None:
    calls = _script(monkeypatch, [RateLimitError("429", retry_after_s=1.0)] * 5 + [None])
    call_structured(_request(max_retries=1), settings=_settings(rate_limit_max_retries=6))
    assert len(calls) == 6


def test_other_errors_keep_the_request_retry_budget(
    monkeypatch: pytest.MonkeyPatch, clock: FakeClock
) -> None:
    err = ProviderHTTPError("busy", status_code=503, retryable=True)
    calls = _script(monkeypatch, [err])
    with pytest.raises(ProviderHTTPError):
        call_structured(_request(max_retries=1), settings=_settings(rate_limit_max_retries=10))
    assert len(calls) == 2


def test_rpm_limiter_spaces_requests(monkeypatch: pytest.MonkeyPatch, clock: FakeClock) -> None:
    _script(monkeypatch, [None])
    settings = _settings(requests_per_minute=10)
    for _ in range(3):
        call_structured(_request(), settings=settings)
    assert clock.sleeps == [0.0, 6.0, 6.0]


def test_rpm_limiter_off_by_default_and_counts_idle_time(
    monkeypatch: pytest.MonkeyPatch, clock: FakeClock
) -> None:
    _script(monkeypatch, [None])
    for _ in range(3):
        call_structured(_request(), settings=_settings())
    assert clock.sleeps == []
    limiter = pacing.RateLimiter(15, clock)
    assert limiter.reserve() == 0.0
    clock.now += 100
    assert limiter.reserve() == 0.0
    assert limiter.reserve() == 4.0


def test_retry_hints_parse_from_provider_text() -> None:
    assert pacing.retry_hint_from_text("Please retry in 34.5s.") == 34.5
    assert pacing.retry_hint_from_text("'retryDelay': '12s'") == 12.0
    assert pacing.retry_hint_from_text("quota exceeded") is None
    body = {"error": {"details": [{"@type": "RetryInfo", "retryDelay": "21s"}]}}
    assert pacing.retry_hint_from_details(body) == 21.0
