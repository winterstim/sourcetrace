import base64
import hashlib
import json
from datetime import date

import httpx
import pytest
import respx
from pydantic import SecretStr

from registry_sync.config import RegistrySyncSettings
from registry_sync.models import (
    EntityWatermark,
    MissingCredentialError,
    RegistrySyncError,
    ResponseSizeExceededError,
)
from registry_sync.sources.companies_house import (
    build_companies_house_client,
    fetch_companies_house_entity,
    validate_companies_house_credentials,
)
from registry_sync.sources.edgar import (
    build_edgar_client,
    fetch_edgar_entity,
    validate_edgar_credentials,
)
from sourcetrace_platform import http as http_mod


def _settings(
    *,
    sec_user_agent: str = "SourceTrace test@example.com",
    ch_api_key: str = "ch-test-key-1234",
    sec_max_rps: float = 8.0,
    ch_max_per_5min: int = 540,
    max_response_bytes: int = 1_000_000,
) -> RegistrySyncSettings:
    return RegistrySyncSettings(
        _env_file=None,
        env="ci",
        database_url=SecretStr("postgres://postgres:postgres@localhost:5432/unused"),
        sec_user_agent=SecretStr(sec_user_agent),
        companies_house_api_key=SecretStr(ch_api_key),
        sec_max_rps=sec_max_rps,
        ch_max_per_5min=ch_max_per_5min,
        max_response_bytes=max_response_bytes,
    )


def _edgar_json(cik: int = 320193, name: str = "Apple Inc.") -> bytes:
    return json.dumps(
        {
            "cik": cik,
            "entityName": name,
            "facts": {
                "us-gaap": {
                    "Assets": {
                        "units": {
                            "USD": [
                                {
                                    "end": "2024-09-28",
                                    "val": 364980000000,
                                    "accn": "0000320193-24-000123",
                                    "fy": 2024,
                                    "fp": "FY",
                                    "form": "10-K",
                                    "filed": "2024-11-01",
                                }
                            ]
                        }
                    }
                }
            },
        }
    ).encode("utf-8")


def _ch_json(num: str = "00102498", name: str = "BP P.L.C.") -> bytes:
    return json.dumps(
        {
            "company_number": num,
            "company_name": name,
            "company_status": "active",
            "type": "plc",
            "date_of_creation": "1909-04-14",
            "sic_codes": ["06100"],
            "registered_office_address": {
                "address_line_1": "1 St James's Square",
                "country": "United Kingdom",
                "locality": "London",
            },
        }
    ).encode("utf-8")


def test_missing_credentials_fail_fast_without_http_calls(isolated_env: None) -> None:
    with respx.mock(assert_all_called=True):
        no_sec = _settings(sec_user_agent="")
        with pytest.raises(MissingCredentialError, match="SEC_USER_AGENT"):
            validate_edgar_credentials(no_sec)

        blank_sec = _settings(sec_user_agent="   ")
        with pytest.raises(MissingCredentialError, match="SEC_USER_AGENT"):
            validate_edgar_credentials(blank_sec)

        newline_sec = _settings(sec_user_agent="SourceTrace\r\nX-Injected: bad")
        with pytest.raises(RegistrySyncError, match="newline"):
            validate_edgar_credentials(newline_sec)

        no_ch = _settings(ch_api_key="")
        with pytest.raises(MissingCredentialError, match="COMPANIES_HOUSE_API_KEY"):
            validate_companies_house_credentials(no_ch)

        blank_ch = _settings(ch_api_key="   ")
        with pytest.raises(MissingCredentialError, match="COMPANIES_HOUSE_API_KEY"):
            validate_companies_house_credentials(blank_ch)


def test_edgar_client_pacing_user_agent_etag_304_and_sha256_skip(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    fake_clock = [100.0]
    sleeps: list[float] = []

    def _fake_monotonic() -> float:
        return fake_clock[0]

    def _fake_sleep(seconds: float) -> None:
        sleeps.append(seconds)
        fake_clock[0] += seconds

    monkeypatch.setattr(http_mod.time, "monotonic", _fake_monotonic)
    monkeypatch.setattr(http_mod.time, "sleep", _fake_sleep)
    monkeypatch.setattr("tenacity.nap.time.sleep", _fake_sleep)

    body = _edgar_json()
    body_hash = hashlib.sha256(body).hexdigest()

    with respx.mock(assert_all_called=True) as mock:
        route1 = mock.get("https://data.sec.gov/api/xbrl/companyfacts/CIK0000320193.json").mock(
            side_effect=[
                httpx.Response(200, content=body, headers={"ETag": '"etag-v1"'}),
                httpx.Response(304, headers={"ETag": '"etag-v1"'}),
                httpx.Response(200, content=body, headers={"ETag": '"etag-v2"'}),
            ]
        )
        with build_edgar_client(_settings(sec_max_rps=8.0)) as client:
            res1 = fetch_edgar_entity(
                client,
                "320193",
                None,
                frozenset({"Assets"}),
                None,
                1_000_000,
            )
            wm = EntityWatermark(
                source="sec_edgar",
                entity_key="0000320193",
                last_filed_date=res1.last_filed_date,
                last_etag=res1.etag,
                last_payload_hash=res1.payload_hash,
            )
            res2 = fetch_edgar_entity(
                client,
                "0000320193",
                wm,
                frozenset({"Assets"}),
                None,
                1_000_000,
            )
            res3 = fetch_edgar_entity(
                client,
                "0000320193",
                wm,
                frozenset({"Assets"}),
                None,
                1_000_000,
            )

    assert res1.status == "fetched"
    assert res1.etag == '"etag-v1"'
    assert res1.payload_hash == body_hash
    assert res2.status == "unchanged"
    assert res3.status == "unchanged"

    assert route1.calls[0].request.headers["User-Agent"] == "SourceTrace test@example.com"
    assert "If-None-Match" not in route1.calls[0].request.headers
    assert route1.calls[1].request.headers["If-None-Match"] == '"etag-v1"'
    # 8 req/s -> 0.125s gap between consecutive calls
    assert pytest.approx(0.125, abs=1e-6) in sleeps


def test_companies_house_basic_auth_window_limit_and_429_backoff(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    fake_clock = [1000.0]
    sleeps: list[float] = []

    def _fake_monotonic() -> float:
        return fake_clock[0]

    def _fake_sleep(seconds: float) -> None:
        sleeps.append(seconds)
        fake_clock[0] += seconds

    monkeypatch.setattr(http_mod.time, "monotonic", _fake_monotonic)
    monkeypatch.setattr(http_mod.time, "sleep", _fake_sleep)
    monkeypatch.setattr("tenacity.nap.time.sleep", _fake_sleep)

    body = _ch_json()
    expected_basic = base64.b64encode(b"ch-test-key-1234:").decode("ascii")

    with respx.mock(assert_all_called=True) as mock:
        route = mock.get("https://api.company-information.service.gov.uk/company/00102498").mock(
            side_effect=[
                httpx.Response(429, headers={"Retry-After": "3"}),
                httpx.Response(200, content=body, headers={"ETag": '"ch-1"'}),
                httpx.Response(304, headers={"ETag": '"ch-1"'}),
            ]
        )
        settings = _settings(ch_max_per_5min=2)
        with build_companies_house_client(settings) as client:
            res1 = fetch_companies_house_entity(
                client, "102498", None, frozenset(), None, 1_000_000
            )
            wm = EntityWatermark(
                source="companies_house",
                entity_key="00102498",
                last_filed_date=None,
                last_etag=res1.etag,
                last_payload_hash=res1.payload_hash,
            )
            res2 = fetch_companies_house_entity(
                client, "00102498", wm, frozenset(), None, 1_000_000
            )

    assert res1.status == "fetched"
    assert res1.requests_made == 2
    assert res1.rate_limit_429_count == 1
    assert res2.status == "unchanged"
    assert res2.requests_made == 1
    assert route.calls[0].request.headers["Authorization"] == f"Basic {expected_basic}"
    assert route.calls[2].request.headers["If-None-Match"] == '"ch-1"'
    # 429 waited 3s, and 3rd request hit 5-min window (max_per_5min=2) and waited ~297s
    assert 3.0 in sleeps
    assert any(s >= 290.0 for s in sleeps)


def test_response_size_cap_enforced_for_content_length_and_body() -> None:
    with respx.mock(assert_all_called=True) as mock:
        mock.get("https://api.company-information.service.gov.uk/company/00102498").mock(
            side_effect=[
                httpx.Response(200, content=b"{}", headers={"Content-Length": "5000"}),
                httpx.Response(200, content=b"x" * 200, headers={"Content-Length": "10"}),
            ]
        )
        settings = _settings(max_response_bytes=100)
        with build_companies_house_client(settings) as client:
            with pytest.raises(ResponseSizeExceededError, match="Content-Length"):
                fetch_companies_house_entity(client, "00102498", None, frozenset(), None, 100)
            with pytest.raises(ResponseSizeExceededError, match="Response body size"):
                fetch_companies_house_entity(client, "00102498", None, frozenset(), None, 100)


def test_edgar_rate_limiter_enforces_at_most_8_rps_across_burst(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    fake_clock = [500.0]

    def _fake_monotonic() -> float:
        return fake_clock[0]

    def _fake_sleep(seconds: float) -> None:
        fake_clock[0] += seconds

    monkeypatch.setattr(http_mod.time, "monotonic", _fake_monotonic)
    monkeypatch.setattr(http_mod.time, "sleep", _fake_sleep)

    body = _edgar_json()
    with respx.mock(assert_all_called=True) as mock:
        mock.get("https://data.sec.gov/api/xbrl/companyfacts/CIK0000320193.json").mock(
            return_value=httpx.Response(200, content=body)
        )
        with build_edgar_client(_settings(sec_max_rps=8.0)) as client:
            start = fake_clock[0]
            for _ in range(10):
                fetch_edgar_entity(
                    client,
                    "0000320193",
                    None,
                    frozenset({"Assets"}),
                    None,
                    1_000_000,
                )
            elapsed = fake_clock[0] - start

    assert elapsed >= 9 * (1.0 / 8.0) - 1e-9
    effective_rps = 9.0 / elapsed
    assert effective_rps <= 8.0 + 1e-9


def test_companies_house_window_enforces_540_per_5min_limit(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    fake_clock = [2000.0]
    request_times: list[float] = []

    def _fake_monotonic() -> float:
        return fake_clock[0]

    def _fake_sleep(seconds: float) -> None:
        fake_clock[0] += seconds

    monkeypatch.setattr(http_mod.time, "monotonic", _fake_monotonic)
    monkeypatch.setattr(http_mod.time, "sleep", _fake_sleep)

    body = _ch_json()
    with respx.mock(assert_all_called=True) as mock:
        mock.get("https://api.company-information.service.gov.uk/company/00102498").mock(
            return_value=httpx.Response(200, content=body)
        )
        with build_companies_house_client(_settings(ch_max_per_5min=540)) as client:
            for _ in range(541):
                fetch_companies_house_entity(
                    client,
                    "00102498",
                    None,
                    frozenset(),
                    None,
                    1_000_000,
                )
                request_times.append(fake_clock[0])

    assert len(request_times) == 541
    # 541st request must be pushed out past the 300s window from request #1
    assert request_times[-1] - request_times[0] >= 300.0


def test_since_bypasses_sha256_skip_while_304_still_skips() -> None:
    body = _edgar_json()
    body_hash = hashlib.sha256(body).hexdigest()
    wm = EntityWatermark(
        source="sec_edgar",
        entity_key="0000320193",
        last_filed_date=date(2024, 11, 1),
        last_etag='"etag-1"',
        last_payload_hash=body_hash,
    )

    with respx.mock(assert_all_called=True) as mock:
        mock.get("https://data.sec.gov/api/xbrl/companyfacts/CIK0000320193.json").mock(
            side_effect=[
                httpx.Response(200, content=body, headers={"ETag": '"etag-1"'}),
                httpx.Response(304, headers={"ETag": '"etag-1"'}),
            ]
        )
        with build_edgar_client(_settings(sec_max_rps=1000.0)) as client:
            res_200 = fetch_edgar_entity(
                client,
                "0000320193",
                wm,
                frozenset({"Assets"}),
                date(2024, 1, 1),
                1_000_000,
            )
            res_304 = fetch_edgar_entity(
                client,
                "0000320193",
                wm,
                frozenset({"Assets"}),
                date(2024, 1, 1),
                1_000_000,
            )

    assert res_200.status == "fetched"
    assert len(res_200.facts) == 1
    assert res_304.status == "unchanged"
