import math
import threading
import time
from collections import deque
from collections.abc import Callable, Mapping
from datetime import UTC, datetime
from email.utils import parsedate_to_datetime
from types import TracebackType
from typing import Self

import httpx
from tenacity import (
    RetryCallState,
    Retrying,
    retry_if_exception_type,
    stop_after_attempt,
    wait_exponential,
)

_WINDOW_SECONDS = 300.0
_MAX_RETRY_AFTER_SECONDS = 60.0


class _RetryableHTTPStatusError(Exception):
    def __init__(self, response: httpx.Response, retry_after: float | None) -> None:
        super().__init__(f"HTTP {response.status_code} for {response.request.url}")
        self.response = response
        self.retry_after = retry_after


def parse_retry_after(header_value: str | None) -> float | None:
    """Parse a numeric or HTTP-date Retry-After header into clamped seconds."""
    if not header_value:
        return None
    stripped = header_value.strip()
    try:
        seconds = float(stripped)
    except ValueError:
        try:
            retry_dt = parsedate_to_datetime(stripped)
        except (TypeError, ValueError):
            return None
        if retry_dt.tzinfo is None:
            retry_dt = retry_dt.replace(tzinfo=UTC)
        seconds = (retry_dt - datetime.now(UTC)).total_seconds()
    if not math.isfinite(seconds):
        return None
    return max(0.0, min(seconds, _MAX_RETRY_AFTER_SECONDS))


def _wait_respecting_retry_after(retry_state: RetryCallState) -> float:
    outcome = retry_state.outcome
    if outcome is not None and outcome.failed:
        exc = outcome.exception()
        if isinstance(exc, _RetryableHTTPStatusError) and exc.retry_after is not None:
            return exc.retry_after
    fallback = wait_exponential(multiplier=0.5, min=0.5, max=30.0)
    return fallback(retry_state)


class RateLimitedClient:
    """Thread-safe rate-limited httpx client with 429/5xx retries respecting Retry-After."""

    def __init__(
        self,
        max_rps: float,
        max_per_5min: int | None = None,
        headers: Mapping[str, str] | None = None,
        auth: tuple[str, str] | None = None,
        *,
        timeout: float = 30.0,
        max_retries: int = 4,
    ) -> None:
        if not math.isfinite(max_rps) or max_rps <= 0:
            raise ValueError("max_rps must be positive")
        if max_per_5min is not None and max_per_5min <= 0:
            raise ValueError("max_per_5min must be positive when provided")
        if max_retries < 0:
            raise ValueError("max_retries must be non-negative")

        self._max_rps = max_rps
        self._max_per_5min = max_per_5min
        self._max_retries = max_retries
        self._lock = threading.Lock()
        self._next_allowed_time = 0.0
        self._window: deque[float] = deque()
        self._client = httpx.Client(
            headers=dict(headers) if headers is not None else None,
            auth=auth,
            timeout=timeout,
            follow_redirects=False,
        )

    def _prune_window(self, target: float) -> None:
        cutoff = target - _WINDOW_SECONDS
        while self._window and self._window[0] <= cutoff:
            self._window.popleft()

    def _acquire_slot(self) -> None:
        with self._lock:
            now = time.monotonic()
            target = max(now, self._next_allowed_time)
            if self._max_per_5min is not None:
                self._prune_window(target)
                if len(self._window) >= self._max_per_5min:
                    target = max(target, self._window[0] + _WINDOW_SECONDS)
                    self._prune_window(target)
                self._window.append(target)
            self._next_allowed_time = target + (1.0 / self._max_rps)
        delay = target - now
        if delay > 0:
            time.sleep(delay)

    def get(
        self,
        url: str,
        *,
        params: Mapping[str, str | int | float] | None = None,
        headers: Mapping[str, str] | None = None,
    ) -> httpx.Response:
        """Send a rate-limited HTTP GET request, retrying 429, 5xx, and transport errors."""
        retrying = Retrying(
            stop=stop_after_attempt(self._max_retries + 1),
            wait=_wait_respecting_retry_after,
            retry=retry_if_exception_type((_RetryableHTTPStatusError, httpx.TransportError)),
            reraise=True,
        )
        try:
            for attempt in retrying:
                with attempt:
                    self._acquire_slot()
                    response = self._client.get(url, params=params, headers=headers)
                    if response.status_code == 429 or 500 <= response.status_code < 600:
                        retry_after = parse_retry_after(response.headers.get("Retry-After"))
                        raise _RetryableHTTPStatusError(response, retry_after)
                    response.raise_for_status()
                    return response
        except _RetryableHTTPStatusError as exc:
            exc.response.raise_for_status()
            return exc.response
        raise AssertionError("Unreachable")

    def add_response_hook(self, callback: Callable[[httpx.Response], None]) -> None:
        """Register a callback invoked with each HTTP response received by the client."""
        self._client.event_hooks.setdefault("response", []).append(callback)

    def close(self) -> None:
        """Close the underlying httpx client."""
        self._client.close()

    def __enter__(self) -> Self:
        return self

    def __exit__(
        self,
        _exc_type: type[BaseException] | None,
        _exc_val: BaseException | None,
        _exc_tb: TracebackType | None,
    ) -> None:
        self.close()
