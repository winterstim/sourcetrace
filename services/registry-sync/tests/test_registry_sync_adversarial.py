import json
from datetime import UTC, datetime, timedelta
from email.utils import format_datetime
from pathlib import Path

import httpx
import pytest
import respx
from pydantic import SecretStr

from registry_sync.config import RegistrySyncSettings
from registry_sync.runner import run_sync
from registry_sync.sources import SOURCE_REGISTRY, SourceHandler
from registry_sync.sources.edgar import build_edgar_client, fetch_edgar_entity
from sourcetrace_platform import http as http_mod
from sourcetrace_platform.db import get_connection


def _settings(
    dsn: str,
    *,
    sec_user_agent: str = "SourceTrace adversarial@example.com",
    ch_api_key: str = "ch-adv-secret-key",
    max_response_bytes: int = 1_000_000,
) -> RegistrySyncSettings:
    return RegistrySyncSettings(
        _env_file=None,
        env="ci",
        database_url=SecretStr(dsn),
        sec_user_agent=SecretStr(sec_user_agent),
        companies_house_api_key=SecretStr(ch_api_key),
        sec_max_rps=1000.0,
        ch_max_per_5min=1000,
        max_response_bytes=max_response_bytes,
    )


def _watchlist(tmp_path: Path, entities: list[tuple[str, str]]) -> Path:
    lines = ["entities:"]
    for src, ext_id in entities:
        lines.append(f"  - source: {src}")
        lines.append(f'    external_id: "{ext_id}"')
    lines.extend(["xbrl_concepts:", "  - Assets"])
    path = tmp_path / "watchlist.yaml"
    path.write_text("\n".join(lines), encoding="utf-8")
    return path


def _valid_edgar_bytes(cik: int, name: str) -> bytes:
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
                                    "val": 500,
                                    "accn": "0000320193-24-000123",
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


def _valid_ch_bytes(num: str, name: str) -> bytes:
    return json.dumps(
        {
            "company_number": num,
            "company_name": name,
            "company_status": "active",
            "type": "plc",
        }
    ).encode("utf-8")


def test_adversarial_429_retry_after_numeric_http_date_and_60s_cap(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    sleeps: list[float] = []

    def _fake_sleep(seconds: float) -> None:
        sleeps.append(seconds)

    monkeypatch.setattr(http_mod.time, "sleep", _fake_sleep)
    monkeypatch.setattr("tenacity.nap.time.sleep", _fake_sleep)

    http_date = format_datetime(datetime.now(UTC) + timedelta(seconds=10), usegmt=True)
    body = _valid_edgar_bytes(320193, "Apple Inc.")
    settings = _settings("postgres://postgres:postgres@localhost:5432/unused")

    with respx.mock(assert_all_called=True) as mock:
        mock.get("https://data.sec.gov/api/xbrl/companyfacts/CIK0000320193.json").mock(
            side_effect=[
                httpx.Response(429, headers={"Retry-After": "2"}),
                httpx.Response(429, headers={"Retry-After": http_date}),
                httpx.Response(429, headers={"Retry-After": "120"}),
                httpx.Response(200, content=body),
            ]
        )
        with build_edgar_client(settings) as client:
            res = fetch_edgar_entity(
                client, "0000320193", None, frozenset({"Assets"}), None, 1_000_000
            )

    assert res.status == "fetched"
    assert res.requests_made == 4
    assert res.rate_limit_429_count == 3
    assert 2.0 in sleeps
    assert 60.0 in sleeps
    assert any(5.0 <= s <= 12.0 for s in sleeps)
    assert all(s <= 60.0 for s in sleeps)


def test_adversarial_404_and_403_do_not_retry_and_isolate_failure(
    clean_registry_sync_db: str,
    tmp_path: Path,
) -> None:
    watchlist = _watchlist(
        tmp_path,
        [
            ("sec_edgar", "0000320193"),
            ("sec_edgar", "0000789019"),
            ("sec_edgar", "0001652044"),
        ],
    )
    settings = _settings(clean_registry_sync_db)

    with respx.mock(assert_all_called=True) as mock:
        r1 = mock.get("https://data.sec.gov/api/xbrl/companyfacts/CIK0000320193.json").mock(
            return_value=httpx.Response(404)
        )
        r2 = mock.get("https://data.sec.gov/api/xbrl/companyfacts/CIK0000789019.json").mock(
            return_value=httpx.Response(403)
        )
        r3 = mock.get("https://data.sec.gov/api/xbrl/companyfacts/CIK0001652044.json").mock(
            return_value=httpx.Response(200, content=_valid_edgar_bytes(1652044, "Alphabet Inc."))
        )
        summary = run_sync(source="sec_edgar", settings=settings, watchlist_path=watchlist)

    assert r1.call_count == 1
    assert r2.call_count == 1
    assert r3.call_count == 1
    assert summary.status == "partial"
    assert summary.entities_succeeded == 1
    assert summary.entities_failed == 2
    assert summary.requests_made == 3
    assert summary.error_summary is not None
    assert "HTTP 404" in summary.error_summary
    assert "HTTP 403" in summary.error_summary


def test_adversarial_read_timeout_retries_and_isolates_failure(
    clean_registry_sync_db: str,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr("tenacity.nap.time.sleep", lambda _: None)
    watchlist = _watchlist(
        tmp_path,
        [
            ("sec_edgar", "0000320193"),
            ("sec_edgar", "0000789019"),
        ],
    )
    settings = _settings(clean_registry_sync_db)

    with respx.mock(assert_all_called=True) as mock:
        r1 = mock.get("https://data.sec.gov/api/xbrl/companyfacts/CIK0000320193.json").mock(
            side_effect=httpx.ReadTimeout("timed out")
        )
        r2 = mock.get("https://data.sec.gov/api/xbrl/companyfacts/CIK0000789019.json").mock(
            return_value=httpx.Response(200, content=_valid_edgar_bytes(789019, "Microsoft Corp"))
        )
        summary = run_sync(source="sec_edgar", settings=settings, watchlist_path=watchlist)

    # max_retries=4 -> 5 attempts on ReadTimeout
    assert r1.call_count == 5
    assert r2.call_count == 1
    assert summary.status == "partial"
    assert summary.entities_succeeded == 1
    assert summary.entities_failed == 1
    with get_connection("registry_sync", settings=settings) as conn:
        rows = conn.execute("SELECT external_id FROM registry_sync.companies").fetchall()
    assert rows == [("0000789019",)]


def test_adversarial_malformed_json_and_non_utf8_bytes_do_not_crash_run(
    clean_registry_sync_db: str,
    tmp_path: Path,
) -> None:
    watchlist = _watchlist(
        tmp_path,
        [
            ("sec_edgar", "0000320193"),
            ("sec_edgar", "0000789019"),
            ("companies_house", "00102498"),
            ("companies_house", "00041424"),
        ],
    )
    settings = _settings(clean_registry_sync_db)

    with respx.mock(assert_all_called=True) as mock:
        mock.get("https://data.sec.gov/api/xbrl/companyfacts/CIK0000320193.json").mock(
            return_value=httpx.Response(200, content=b"{truncated-json")
        )
        mock.get("https://data.sec.gov/api/xbrl/companyfacts/CIK0000789019.json").mock(
            return_value=httpx.Response(200, content=b"\xff\xfe\xfa\xfb")
        )
        mock.get("https://api.company-information.service.gov.uk/company/00102498").mock(
            return_value=httpx.Response(200, content=b"not json at all")
        )
        mock.get("https://api.company-information.service.gov.uk/company/00041424").mock(
            return_value=httpx.Response(200, content=_valid_ch_bytes("00041424", "Unilever PLC"))
        )
        summary = run_sync(source="all", settings=settings, watchlist_path=watchlist)

    assert summary.status == "partial"
    assert summary.entities_requested == 4
    assert summary.entities_succeeded == 1
    assert summary.entities_failed == 3
    with get_connection("registry_sync", settings=settings) as conn:
        rows = conn.execute("SELECT external_id FROM registry_sync.companies").fetchall()
    assert rows == [("00041424",)]


def test_adversarial_malformed_accn_non_finite_val_and_wrong_id_in_payload(
    clean_registry_sync_db: str,
    tmp_path: Path,
) -> None:
    watchlist = _watchlist(
        tmp_path,
        [
            ("sec_edgar", "0000320193"),
            ("sec_edgar", "0000789019"),
            ("companies_house", "00102498"),
            ("sec_edgar", "0001652044"),
        ],
    )
    settings = _settings(clean_registry_sync_db)

    bad_accn = json.dumps(
        {
            "cik": 320193,
            "entityName": "Apple Inc.",
            "facts": {
                "us-gaap": {
                    "Assets": {
                        "units": {
                            "USD": [
                                {
                                    "end": "2024-09-28",
                                    "val": 100,
                                    "accn": "BAD-ACCN-1",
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

    # Python json.loads accepts NaN by default, which EdgarFactItem must reject as non-finite
    nan_val = (
        b'{"cik": 789019, "entityName": "Microsoft Corp", "facts": {"us-gaap": {"Assets": '
        b'{"units": {"USD": [{"end": "2024-06-30", "val": NaN, '
        b'"accn": "0000789019-24-000011", "form": "10-K", "filed": "2024-07-30"}]}}}}}'
    )

    wrong_ch = _valid_ch_bytes("00041424", "Wrong Company")

    with respx.mock(assert_all_called=True) as mock:
        mock.get("https://data.sec.gov/api/xbrl/companyfacts/CIK0000320193.json").mock(
            return_value=httpx.Response(200, content=bad_accn)
        )
        mock.get("https://data.sec.gov/api/xbrl/companyfacts/CIK0000789019.json").mock(
            return_value=httpx.Response(200, content=nan_val)
        )
        mock.get("https://api.company-information.service.gov.uk/company/00102498").mock(
            return_value=httpx.Response(200, content=wrong_ch)
        )
        mock.get("https://data.sec.gov/api/xbrl/companyfacts/CIK0001652044.json").mock(
            return_value=httpx.Response(200, content=_valid_edgar_bytes(1652044, "Alphabet Inc."))
        )
        summary = run_sync(source="all", settings=settings, watchlist_path=watchlist)

    assert summary.status == "partial"
    assert summary.entities_succeeded == 1
    assert summary.entities_failed == 3
    with get_connection("registry_sync", settings=settings) as conn:
        rows = conn.execute("SELECT external_id FROM registry_sync.companies").fetchall()
    assert rows == [("0001652044",)]


def test_adversarial_oversized_response_fails_entity_without_crashing_run(
    clean_registry_sync_db: str,
    tmp_path: Path,
) -> None:
    watchlist = _watchlist(
        tmp_path,
        [
            ("sec_edgar", "0000320193"),
            ("sec_edgar", "0000789019"),
        ],
    )
    good_bytes = _valid_edgar_bytes(789019, "Microsoft Corp")
    settings = _settings(clean_registry_sync_db, max_response_bytes=len(good_bytes) + 64)

    with respx.mock(assert_all_called=True) as mock:
        mock.get("https://data.sec.gov/api/xbrl/companyfacts/CIK0000320193.json").mock(
            return_value=httpx.Response(200, content=b"{" + b" " * 2000 + b"}")
        )
        mock.get("https://data.sec.gov/api/xbrl/companyfacts/CIK0000789019.json").mock(
            return_value=httpx.Response(200, content=good_bytes)
        )
        summary = run_sync(source="sec_edgar", settings=settings, watchlist_path=watchlist)

    assert summary.status == "partial"
    assert summary.entities_succeeded == 1
    assert summary.entities_failed == 1
    assert summary.error_summary is not None
    assert "exceeds cap" in summary.error_summary


def test_adversarial_error_summary_redacts_secrets_and_truncates_to_2000_chars(
    clean_registry_sync_db: str,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    watchlist = _watchlist(tmp_path, [("sec_edgar", "0000320193")])
    secret_ua = "SourceTrace super-secret-ua-token-xyz"
    secret_ch = "ch-super-secret-token-987"
    settings = _settings(
        clean_registry_sync_db,
        sec_user_agent=secret_ua,
        ch_api_key=secret_ch,
    )

    def _leaky_fetch(*_args: object, **_kwargs: object) -> object:
        raise httpx.HTTPError(f"boom with {secret_ua} and {secret_ch} and " + ("X" * 2500))

    patched_registry = {
        **SOURCE_REGISTRY,
        "sec_edgar": SourceHandler(
            name="sec_edgar",
            validate_credentials=lambda _s: None,
            build_client=build_edgar_client,
            fetch_entity=_leaky_fetch,  # type: ignore[arg-type]
        ),
    }
    monkeypatch.setattr("registry_sync.sources.SOURCE_REGISTRY", patched_registry)

    summary = run_sync(source="sec_edgar", settings=settings, watchlist_path=watchlist)

    assert summary.status == "failed"
    assert summary.error_summary is not None
    assert len(summary.error_summary) <= 2000
    assert secret_ua not in summary.error_summary
    assert secret_ch not in summary.error_summary
    assert "***REDACTED***" in summary.error_summary

    with get_connection("registry_sync", settings=settings) as conn:
        row = conn.execute(
            "SELECT error_summary FROM registry_sync.sync_status WHERE run_id = %s",
            (summary.run_id,),
        ).fetchone()
    assert row is not None
    assert row[0] == summary.error_summary
