"""Retry pacing and client-side request-rate limiting for provider calls.

All waiting goes through a ``Clock`` so tests can run with a fake clock and never sleep.
"""

import asyncio
import math
import random
import re
import threading
import time
from collections.abc import Mapping
from typing import Any, Protocol

from llm_adapter.models import AdapterError, RateLimitError

_MAX_HINT_S = 600.0
_RETRY_IN_RE = re.compile(r"retry\s+(?:in|after)\s+(\d+(?:\.\d+)?)\s*(ms|s|sec|seconds)?", re.I)
_RETRY_DELAY_RE = re.compile(r"retry_?delay['\"]?\s*[:=]\s*['\"]?(\d+(?:\.\d+)?)\s*(ms|s)?", re.I)


class Clock(Protocol):
    """Time source used for pacing; replaceable in tests."""

    def monotonic(self) -> float:
        """Return a monotonic timestamp in seconds."""

    def sleep(self, seconds: float) -> None:
        """Block for ``seconds``."""

    async def asleep(self, seconds: float) -> None:
        """Await for ``seconds``."""


class SystemClock:
    """Real clock."""

    def monotonic(self) -> float:
        """Return the monotonic time."""
        return time.monotonic()

    def sleep(self, seconds: float) -> None:
        """Sleep the current thread."""
        if seconds > 0:
            time.sleep(seconds)

    async def asleep(self, seconds: float) -> None:
        """Sleep the current task."""
        if seconds > 0:
            await asyncio.sleep(seconds)


_clock: Clock = SystemClock()
_rng = random.Random()
_limiters: dict[tuple[str, str, int], "RateLimiter"] = {}
_limiters_lock = threading.Lock()


def get_clock() -> Clock:
    """Return the active clock."""
    return _clock


def set_clock(clock: Clock | None) -> None:
    """Install a clock (or restore the real one with None) and drop cached limiters."""
    global _clock
    _clock = clock if clock is not None else SystemClock()
    reset_limiters()
    from llm_adapter.breaker import reset_breakers

    reset_breakers()


def set_jitter_source(rng: random.Random | None) -> None:
    """Install a seeded random source for jitter (None restores a fresh one)."""
    global _rng
    _rng = rng if rng is not None else random.Random()


def reset_limiters() -> None:
    """Forget all request-rate limiters."""
    with _limiters_lock:
        _limiters.clear()


def retry_hint_from_text(text: str) -> float | None:
    """Read a provider retry delay from an error message or JSON body ("retry in 34.5s")."""
    for pattern in (_RETRY_DELAY_RE, _RETRY_IN_RE):
        match = pattern.search(text)
        if match is None:
            continue
        value = float(match.group(1))
        if (match.group(2) or "s").lower() == "ms":
            value /= 1000.0
        if math.isfinite(value) and value >= 0:
            return min(value, _MAX_HINT_S)
    return None


def retry_hint_from_details(details: Any) -> float | None:
    """Find a RetryInfo ``retryDelay`` ("34s") inside a decoded provider error body."""
    if isinstance(details, Mapping):
        for key, value in details.items():
            if str(key).lower() in {"retrydelay", "retry_delay"} and isinstance(value, str):
                return retry_hint_from_text(f"retryDelay: {value}")
            found = retry_hint_from_details(value)
            if found is not None:
                return found
    elif isinstance(details, list | tuple):
        for item in details:
            found = retry_hint_from_details(item)
            if found is not None:
                return found
    return None


class RateLimiter:
    """Spaces requests at least ``60 / requests_per_minute`` seconds apart."""

    def __init__(self, requests_per_minute: int, clock: Clock) -> None:
        if requests_per_minute < 1:
            raise ValueError("requests_per_minute must be at least 1")
        self._interval = 60.0 / requests_per_minute
        self._clock = clock
        self._next_slot: float | None = None
        self._lock = threading.Lock()

    def reserve(self) -> float:
        """Claim the next send slot and return how long the caller must wait for it."""
        with self._lock:
            now = self._clock.monotonic()
            slot = now if self._next_slot is None else max(now, self._next_slot)
            self._next_slot = slot + self._interval
            return slot - now

    def acquire(self) -> None:
        """Block until a slot is available."""
        self._clock.sleep(self.reserve())

    async def aacquire(self) -> None:
        """Await until a slot is available."""
        await self._clock.asleep(self.reserve())


def limiter_for(provider: str, model: str, requests_per_minute: int) -> RateLimiter | None:
    """Return the shared limiter for a provider/model, or None when limiting is off."""
    if requests_per_minute <= 0:
        return None
    key = (provider, model, requests_per_minute)
    with _limiters_lock:
        limiter = _limiters.get(key)
        if limiter is None:
            limiter = RateLimiter(requests_per_minute, _clock)
            _limiters[key] = limiter
        return limiter


def retry_ceiling(attempt: int, *, base_s: float, cap_s: float) -> float:
    """Exponential backoff ceiling before jitter for the given (1-based) failed attempt."""
    return min(cap_s, base_s * (2 ** max(0, attempt - 1)))


def plan_wait(exc: BaseException | None, attempt: int, *, base_s: float, cap_s: float) -> float:
    """Minimum wait before the next attempt: the provider hint when given, else the backoff
    floor (half the exponential ceiling)."""
    if isinstance(exc, AdapterError) and exc.retry_after_s is not None:
        return exc.retry_after_s
    return retry_ceiling(attempt, base_s=base_s, cap_s=cap_s) / 2.0


def compute_wait(exc: BaseException | None, attempt: int, *, base_s: float, cap_s: float) -> float:
    """Wait before the next attempt: honour the provider hint exactly, else equal-jitter backoff."""
    if isinstance(exc, AdapterError) and exc.retry_after_s is not None:
        return exc.retry_after_s
    ceiling = retry_ceiling(attempt, base_s=base_s, cap_s=cap_s)
    return ceiling / 2.0 + _rng.uniform(0.0, ceiling / 2.0)


def allowed_retries(
    exc: BaseException | None, max_retries: int, rate_limit_max_retries: int | None
) -> int:
    """Retry budget for this error: rate limits may get a larger one than other failures."""
    if isinstance(exc, RateLimitError) and rate_limit_max_retries is not None:
        return max(max_retries, rate_limit_max_retries)
    return max_retries
