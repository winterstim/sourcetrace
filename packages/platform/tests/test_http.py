from concurrent.futures import ThreadPoolExecutor
from datetime import UTC, datetime, timedelta
from email.utils import format_datetime

import httpx
import pytest
import respx

from sourcetrace_platform import http as http_mod
from sourcetrace_platform.http import RateLimitedClient, parse_retry_after


@pytest.mark.parametrize(
    ("kwargs", "match"),
    [
        ({"max_rps": 0.0}, "max_rps"),
        ({"max_rps": -2.0}, "max_rps"),
        ({"max_rps": float("nan")}, "max_rps"),
        ({"max_rps": float("inf")}, "max_rps"),
        ({"max_rps": 1.0, "max_per_5min": 0}, "max_per_5min"),
        ({"max_rps": 1.0, "max_per_5min": -10}, "max_per_5min"),
        ({"max_rps": 1.0, "max_retries": -1}, "max_retries"),
    ],
)
def test_rate_limited_client_invalid_args_raise_value_error(
    kwargs: dict[str, object],
    match: str,
) -> None:
    with pytest.raises(ValueError, match=match):
        RateLimitedClient(**kwargs)  # type: ignore[arg-type]


def test_rate_limited_client_respects_retry_after_and_retries_5xx(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    sleeps: list[float] = []
    monkeypatch.setattr(http_mod.time, "sleep", sleeps.append)
    monkeypatch.setattr("tenacity.nap.time.sleep", sleeps.append)

    with respx.mock(assert_all_called=True) as mock:
        route_429 = mock.get("https://api.example.com/item").mock(
            side_effect=[
                httpx.Response(429, headers={"Retry-After": "2"}),
                httpx.Response(503),
                httpx.Response(200, json={"ok": True}),
            ]
        )
        with RateLimitedClient(
            max_rps=100.0,
            max_per_5min=10,
            headers={"User-Agent": "SourceTrace test@example.com"},
            max_retries=3,
        ) as client:
            resp = client.get("https://api.example.com/item")

    assert resp.status_code == 200
    assert resp.json() == {"ok": True}
    assert route_429.call_count == 3
    assert 2.0 in sleeps


def test_rate_limited_client_retry_after_http_date_and_clamping(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    sleeps: list[float] = []
    monkeypatch.setattr(http_mod.time, "sleep", sleeps.append)
    monkeypatch.setattr("tenacity.nap.time.sleep", sleeps.append)

    future_http_date = format_datetime(datetime.now(UTC) + timedelta(seconds=5), usegmt=True)
    past_http_date = format_datetime(datetime.now(UTC) - timedelta(seconds=30), usegmt=True)

    with respx.mock(assert_all_called=True) as mock:
        route = mock.get("https://api.example.com/dates").mock(
            side_effect=[
                httpx.Response(429, headers={"Retry-After": future_http_date}),
                httpx.Response(429, headers={"Retry-After": past_http_date}),
                httpx.Response(429, headers={"Retry-After": "999"}),
                httpx.Response(429, headers={"Retry-After": "nan"}),
                httpx.Response(429, headers={"Retry-After": "inf"}),
                httpx.Response(429, headers={"Retry-After": "not-a-valid-date"}),
                httpx.Response(200, text="recovered"),
            ]
        )
        with RateLimitedClient(max_rps=1000.0, max_retries=7) as client:
            resp = client.get("https://api.example.com/dates")

    assert resp.status_code == 200
    assert resp.text == "recovered"
    assert route.call_count == 7
    # Future HTTP-date (~5s), past HTTP-date clamped to 0.0, 999 clamped to 60.0, invalid -> backoff
    assert any(1.0 <= s <= 6.0 for s in sleeps)
    assert 0.0 in sleeps
    assert 60.0 in sleeps


def test_rate_limited_client_429_exhaustion_raises_http_status_error(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    sleeps: list[float] = []
    monkeypatch.setattr(http_mod.time, "sleep", sleeps.append)
    monkeypatch.setattr("tenacity.nap.time.sleep", sleeps.append)

    with respx.mock(assert_all_called=True) as mock:
        route = mock.get("https://api.example.com/throttled").mock(
            return_value=httpx.Response(429, headers={"Retry-After": "0.1"})
        )
        with (
            RateLimitedClient(max_rps=1000.0, max_retries=2) as client,
            pytest.raises(httpx.HTTPStatusError) as exc_info,
        ):
            client.get("https://api.example.com/throttled")

    assert exc_info.value.response.status_code == 429
    assert route.call_count == 3


def test_rate_limited_client_5xx_exhaustion_raises_http_status_error(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    sleeps: list[float] = []
    monkeypatch.setattr(http_mod.time, "sleep", sleeps.append)
    monkeypatch.setattr("tenacity.nap.time.sleep", sleeps.append)

    with respx.mock(assert_all_called=True) as mock:
        route = mock.get("https://api.example.com/down").mock(return_value=httpx.Response(502))
        with (
            RateLimitedClient(max_rps=1000.0, max_retries=2) as client,
            pytest.raises(httpx.HTTPStatusError) as exc_info,
        ):
            client.get("https://api.example.com/down")

    assert exc_info.value.response.status_code == 502
    assert route.call_count == 3


def test_rate_limited_client_retries_transport_error_and_exhausts(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    sleeps: list[float] = []
    monkeypatch.setattr(http_mod.time, "sleep", sleeps.append)
    monkeypatch.setattr("tenacity.nap.time.sleep", sleeps.append)

    with respx.mock(assert_all_called=True) as mock:
        recover_route = mock.get("https://api.example.com/flaky").mock(
            side_effect=[
                httpx.ConnectError("tcp reset"),
                httpx.Response(200, text="ok"),
            ]
        )
        fail_route = mock.get("https://api.example.com/dead").mock(
            side_effect=httpx.ReadTimeout("timed out")
        )
        with RateLimitedClient(max_rps=1000.0, max_retries=2) as client:
            assert client.get("https://api.example.com/flaky").text == "ok"
            with pytest.raises(httpx.ReadTimeout):
                client.get("https://api.example.com/dead")

    assert recover_route.call_count == 2
    assert fail_route.call_count == 3


def test_rate_limited_client_does_not_retry_4xx_and_enforces_rps_and_5min_window(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    now = 100.0
    recorded_sleeps: list[float] = []

    def fake_monotonic() -> float:
        return now

    def fake_sleep(seconds: float) -> None:
        nonlocal now
        recorded_sleeps.append(round(seconds, 4))
        now += seconds

    monkeypatch.setattr(http_mod.time, "monotonic", fake_monotonic)
    monkeypatch.setattr(http_mod.time, "sleep", fake_sleep)

    with respx.mock(assert_all_called=True) as mock:
        ok_route = mock.get("https://api.example.com/ok").mock(
            return_value=httpx.Response(200, text="ok")
        )
        forbidden_route = mock.get("https://api.example.com/forbidden").mock(
            return_value=httpx.Response(403)
        )
        not_found_route = mock.get("https://api.example.com/missing").mock(
            return_value=httpx.Response(404)
        )
        with RateLimitedClient(max_rps=2.0, max_per_5min=2) as client:
            assert client.get("https://api.example.com/ok").text == "ok"
            assert client.get("https://api.example.com/ok").text == "ok"
            with pytest.raises(httpx.HTTPStatusError):
                client.get("https://api.example.com/forbidden")
            with pytest.raises(httpx.HTTPStatusError):
                client.get("https://api.example.com/missing")

    assert ok_route.call_count == 2
    assert forbidden_route.call_count == 1
    assert not_found_route.call_count == 1
    assert any(s == 0.5 for s in recorded_sleeps)
    assert any(s >= 299.0 for s in recorded_sleeps)


def test_rate_limited_client_passes_auth_headers_and_params() -> None:
    with respx.mock(assert_all_called=True) as mock:
        route = mock.get("https://api.example.com/resource").mock(
            return_value=httpx.Response(200, json={"ok": True})
        )
        with RateLimitedClient(
            max_rps=100.0,
            max_per_5min=None,
            headers={"User-Agent": "SourceTrace test@example.com", "X-Default": "1"},
            auth=("api-key", ""),
        ) as client:
            resp = client.get(
                "https://api.example.com/resource",
                params={"page": 2},
                headers={"X-Custom": "yes"},
            )

    assert resp.status_code == 200
    assert resp.json() == {"ok": True}
    request = route.calls[0].request
    assert request.headers["user-agent"] == "SourceTrace test@example.com"
    assert request.headers["x-default"] == "1"
    assert request.headers["x-custom"] == "yes"
    assert request.headers["authorization"].startswith("Basic ")
    assert "page=2" in str(request.url)


def test_rate_limited_client_thread_safety_concurrent_pacing(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    sleeps: list[float] = []
    monkeypatch.setattr(http_mod.time, "sleep", sleeps.append)

    with respx.mock(assert_all_called=True) as mock:
        route = mock.get("https://api.example.com/concurrent").mock(
            return_value=httpx.Response(200, text="ok")
        )
        with (
            RateLimitedClient(max_rps=10.0, max_per_5min=100) as client,
            ThreadPoolExecutor(max_workers=6) as executor,
        ):
            results = list(
                executor.map(
                    lambda _idx: client.get("https://api.example.com/concurrent").status_code,
                    range(12),
                )
            )

    assert results == [200] * 12
    assert route.call_count == 12
    assert len(client._window) == 12
    assert len(sleeps) >= 11


def test_rate_limited_client_does_not_follow_redirects() -> None:
    with respx.mock(assert_all_called=True) as mock:
        redirect_route = mock.get("https://api.example.com/start").mock(
            return_value=httpx.Response(
                302,
                headers={"Location": "https://other.example.com/leak"},
            )
        )
        with RateLimitedClient(
            max_rps=100.0,
            auth=("api-key", ""),
        ) as client:
            assert client._client.follow_redirects is False
            with pytest.raises(httpx.HTTPStatusError) as exc_info:
                client.get("https://api.example.com/start")

    assert exc_info.value.response.status_code == 302
    assert exc_info.value.response.headers["location"] == "https://other.example.com/leak"
    assert redirect_route.call_count == 1


def test_parse_retry_after_and_response_hook() -> None:
    assert parse_retry_after(None) is None
    assert parse_retry_after("2.5") == 2.5
    assert parse_retry_after("-3") == 0.0
    assert parse_retry_after("999") == 60.0
    assert parse_retry_after("not-a-date") is None

    seen_statuses: list[int] = []
    with respx.mock(assert_all_called=True) as mock:
        mock.get("https://api.example.com/hook").mock(
            side_effect=[
                httpx.Response(429, headers={"Retry-After": "0"}),
                httpx.Response(200, text="ok"),
            ]
        )
        with RateLimitedClient(max_rps=1000.0, max_retries=2) as client:
            client.add_response_hook(lambda resp: seen_statuses.append(resp.status_code))
            resp = client.get("https://api.example.com/hook")

    assert resp.status_code == 200
    assert seen_statuses == [429, 200]
