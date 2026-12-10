import io
import json
from datetime import UTC, date, datetime
from decimal import Decimal
from pathlib import Path
from uuid import uuid4

import httpx
import psycopg
import pytest
import respx
from pydantic import SecretStr

from registry_sync.config import RegistrySyncSettings
from registry_sync.models import (
    CompanyRecord,
    FetchResult,
    MissingCredentialError,
    SyncTarget,
)
from registry_sync.runner import run_sync
from registry_sync.store import insert_sync_status, persist_entity_sync
from sourcetrace_platform.db import get_connection
from sourcetrace_platform.logging import configure_logging


def _db_settings(
    dsn: str,
    *,
    sec_user_agent: str = "SourceTrace test@example.com",
    ch_api_key: str = "ch-secret-test-key",
) -> RegistrySyncSettings:
    return RegistrySyncSettings(
        _env_file=None,
        env="ci",
        database_url=SecretStr(dsn),
        sec_user_agent=SecretStr(sec_user_agent),
        companies_house_api_key=SecretStr(ch_api_key),
        sec_max_rps=1000.0,
        ch_max_per_5min=1000,
    )


def _write_watchlist(tmp_path: Path, entities: list[tuple[str, str]]) -> Path:
    lines = ["entities:"]
    for src, ext_id in entities:
        lines.append(f"  - source: {src}")
        lines.append(f'    external_id: "{ext_id}"')
    lines.extend(
        [
            "xbrl_concepts:",
            "  - Revenues",
            "  - Assets",
            "  - NetIncomeLoss",
            "  - EntityCommonStockSharesOutstanding",
        ]
    )
    path = tmp_path / "watchlist.yaml"
    path.write_text("\n".join(lines), encoding="utf-8")
    return path


def _edgar_fixture(cik: int, name: str) -> bytes:
    return json.dumps(
        {
            "cik": cik,
            "entityName": name,
            "facts": {
                "dei": {
                    "EntityCommonStockSharesOutstanding": {
                        "units": {
                            "shares": [
                                {
                                    "end": "2024-09-28",
                                    "val": 15000000,
                                    "accn": "0000320193-24-000123",
                                    "fy": 2024,
                                    "fp": "FY",
                                    "form": "10-K",
                                    "filed": "2024-11-01",
                                }
                            ]
                        }
                    }
                },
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
                    },
                    "Revenues": {
                        "units": {
                            "USD": [
                                {
                                    "start": "2023-10-01",
                                    "end": "2024-09-28",
                                    "val": 391035000000,
                                    "accn": "0000320193-24-000123",
                                    "fy": 2024,
                                    "fp": "FY",
                                    "form": "10-K",
                                    "filed": "2024-11-01",
                                },
                                {
                                    "start": "2022-10-01",
                                    "end": "2023-09-30",
                                    "val": 383285000000,
                                    "accn": "0000320193-23-000106",
                                    "fy": 2023,
                                    "fp": "FY",
                                    "form": "10-K",
                                    "filed": "2023-11-03",
                                },
                            ]
                        }
                    },
                },
            },
        }
    ).encode("utf-8")


def _ch_fixture(num: str, name: str) -> bytes:
    return json.dumps(
        {
            "company_number": num,
            "company_name": name,
            "company_status": "active",
            "type": "plc",
            "date_of_creation": "1909-04-14",
            "sic_codes": ["06100"],
            "registered_office_address": {
                "address_line_1": "CANARY_1_STREET_DROP_ME",
                "country": "United Kingdom",
                "locality": "London",
            },
        }
    ).encode("utf-8")


def test_rerun_idempotency_nulls_not_distinct_and_unchanged_skips(
    clean_registry_sync_db: str,
    tmp_path: Path,
) -> None:
    watchlist = _write_watchlist(
        tmp_path,
        [("sec_edgar", "0000320193"), ("companies_house", "00102498")],
    )
    settings = _db_settings(clean_registry_sync_db)
    edgar_bytes = _edgar_fixture(320193, "Apple Inc.")
    ch_bytes = _ch_fixture("00102498", "BP p.l.c.")

    with respx.mock(assert_all_called=True) as mock:
        mock.get("https://data.sec.gov/api/xbrl/companyfacts/CIK0000320193.json").mock(
            side_effect=[
                httpx.Response(200, content=edgar_bytes, headers={"ETag": '"sec-1"'}),
                httpx.Response(304, headers={"ETag": '"sec-1"'}),
                httpx.Response(200, content=edgar_bytes, headers={"ETag": '"sec-1"'}),
            ]
        )
        mock.get("https://api.company-information.service.gov.uk/company/00102498").mock(
            side_effect=[
                httpx.Response(200, content=ch_bytes, headers={"ETag": '"ch-1"'}),
                httpx.Response(200, content=ch_bytes, headers={"ETag": '"ch-1"'}),
                httpx.Response(304, headers={"ETag": '"ch-1"'}),
            ]
        )

        run1 = run_sync(settings=settings, watchlist_path=watchlist)
        run2 = run_sync(settings=settings, watchlist_path=watchlist)
        run3 = run_sync(settings=settings, watchlist_path=watchlist)

    assert run1.status == "completed"
    assert run1.entities_succeeded == 2
    assert run1.entities_skipped_unchanged == 0
    assert run1.facts_upserted == 4

    assert run2.status == "completed"
    assert run2.entities_succeeded == 0
    assert run2.entities_skipped_unchanged == 2
    assert run2.facts_upserted == 0

    assert run3.status == "completed"
    assert run3.entities_succeeded == 0
    assert run3.entities_skipped_unchanged == 2

    with get_connection("registry_sync", settings=settings) as conn:
        company_count = conn.execute("SELECT count(*) FROM registry_sync.companies").fetchone()
        fact_count = conn.execute("SELECT count(*) FROM registry_sync.company_facts").fetchone()
        null_start_facts = conn.execute(
            "SELECT concept FROM registry_sync.company_facts "
            "WHERE period_start IS NULL ORDER BY concept"
        ).fetchall()

        # Verify NULLS NOT DISTINCT deduplicates re-upserted balance-sheet facts (period_start NULL)
        run4_id = uuid4()
        insert_sync_status(
            conn,
            run_id=run4_id,
            source="sec_edgar",
            started_at=datetime.now(UTC),
            entities_requested=1,
            config_snapshot={},
        )
        from registry_sync.sources.edgar import parse_edgar_company_facts

        company, facts, max_filed = parse_edgar_company_facts(
            edgar_bytes,
            expected_cik10="0000320193",
            source_url="https://data.sec.gov/api/xbrl/companyfacts/CIK0000320193.json",
            payload_hash="c" * 64,
            allowlisted_concepts=frozenset(
                {"Revenues", "Assets", "NetIncomeLoss", "EntityCommonStockSharesOutstanding"}
            ),
        )
        persist_entity_sync(
            conn,
            run_id=run4_id,
            target=SyncTarget(source="sec_edgar", external_id="0000320193"),
            result=FetchResult(
                status="fetched",
                company=company,
                facts=facts,
                etag='"sec-2"',
                payload_hash="c" * 64,
                last_filed_date=max_filed,
                requests_made=1,
                rate_limit_429_count=0,
            ),
            synced_at=datetime.now(UTC),
        )
        fact_count_after = conn.execute(
            "SELECT count(*) FROM registry_sync.company_facts"
        ).fetchone()

    assert company_count == (2,)
    assert fact_count == (4,)
    assert fact_count_after == (4,)
    assert null_start_facts == [("Assets",), ("EntityCommonStockSharesOutstanding",)]


def test_canary_pii_never_persisted_to_postgres_or_emitted_in_logs(
    clean_registry_sync_db: str,
    tmp_path: Path,
) -> None:
    canaries = [
        "CANARY_OFFICER_ALICE_SMITH",
        "CANARY_OFFICER_BOB_JONES",
        "1968-03-21",
        "1971-11-09",
        "alice.private@example.com",
        "bob.private@example.co.uk",
        "CANARY_99_PRIVATE_CLOSE",
        "CANARY_SUITE_404",
        "CANARY_EC1A_1BB",
        "CANARY_742_EVERGREEN_TERRACE",
        "CANARY_APT_2B",
        "CANARY_95014",
    ]
    watchlist = _write_watchlist(
        tmp_path,
        [("sec_edgar", "0000320193"), ("companies_house", "00102498")],
    )
    settings = _db_settings(clean_registry_sync_db)
    log_stream = io.StringIO()
    configure_logging("registry_sync", settings, stream=log_stream)

    sec_payload = json.dumps(
        {
            "cik": 320193,
            "entityName": "Apple Inc.",
            "officers": [
                {
                    "name": "CANARY_OFFICER_ALICE_SMITH",
                    "date_of_birth": "1968-03-21",
                    "email": "alice.private@example.com",
                }
            ],
            "address_line_1": "CANARY_742_EVERGREEN_TERRACE",
            "address_line_2": "CANARY_APT_2B",
            "postal_code": "CANARY_95014",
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
                                    "officer_name": "CANARY_OFFICER_ALICE_SMITH",
                                    "date_of_birth": "1968-03-21",
                                    "email": "alice.private@example.com",
                                    "address_line_1": "CANARY_742_EVERGREEN_TERRACE",
                                    "address_line_2": "CANARY_APT_2B",
                                    "postal_code": "CANARY_95014",
                                }
                            ]
                        }
                    }
                }
            },
        }
    ).encode("utf-8")

    ch_payload = json.dumps(
        {
            "company_number": "00102498",
            "company_name": "BP p.l.c.",
            "company_status": "active",
            "type": "plc",
            "date_of_creation": "1909-04-14",
            "sic_codes": ["06100"],
            "officers": [
                {
                    "name": "CANARY_OFFICER_BOB_JONES",
                    "date_of_birth": "1971-11-09",
                    "email": "bob.private@example.co.uk",
                }
            ],
            "registered_office_address": {
                "address_line_1": "CANARY_99_PRIVATE_CLOSE",
                "address_line_2": "CANARY_SUITE_404",
                "postal_code": "CANARY_EC1A_1BB",
                "country": "United Kingdom",
                "locality": "London",
            },
        }
    ).encode("utf-8")

    with respx.mock(assert_all_called=True) as mock:
        mock.get("https://data.sec.gov/api/xbrl/companyfacts/CIK0000320193.json").mock(
            return_value=httpx.Response(200, content=sec_payload)
        )
        mock.get("https://api.company-information.service.gov.uk/company/00102498").mock(
            return_value=httpx.Response(200, content=ch_payload)
        )
        summary = run_sync(source="all", settings=settings, watchlist_path=watchlist)

    assert summary.status == "completed"
    assert summary.entities_succeeded == 2
    assert summary.facts_upserted == 1

    with get_connection("registry_sync", settings=settings) as conn:
        companies_rows = conn.execute("SELECT * FROM registry_sync.companies").fetchall()
        facts_rows = conn.execute("SELECT * FROM registry_sync.company_facts").fetchall()
        watermark_rows = conn.execute("SELECT * FROM registry_sync.watermarks").fetchall()
        status_rows = conn.execute("SELECT * FROM registry_sync.sync_status").fetchall()

    db_dump = repr((companies_rows, facts_rows, watermark_rows, status_rows))
    logs_dump = log_stream.getvalue()
    for canary in canaries:
        assert canary not in db_dump
        assert canary not in logs_dump


def test_nulls_not_distinct_updates_balance_sheet_fact_in_place(
    clean_registry_sync_db: str,
    tmp_path: Path,
) -> None:
    watchlist = _write_watchlist(tmp_path, [("sec_edgar", "0000320193")])
    settings = _db_settings(clean_registry_sync_db)

    payload_v1 = json.dumps(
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

    payload_v2 = json.dumps(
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
                                    "val": 365000000000,
                                    "accn": "0000320193-24-000123",
                                    "fy": 2024,
                                    "fp": "FY",
                                    "form": "10-K",
                                    "filed": "2024-11-02",
                                }
                            ]
                        }
                    }
                }
            },
        }
    ).encode("utf-8")

    with respx.mock(assert_all_called=True) as mock:
        mock.get("https://data.sec.gov/api/xbrl/companyfacts/CIK0000320193.json").mock(
            side_effect=[
                httpx.Response(200, content=payload_v1, headers={"ETag": '"v1"'}),
                httpx.Response(200, content=payload_v2, headers={"ETag": '"v2"'}),
            ]
        )
        run1 = run_sync(source="sec_edgar", settings=settings, watchlist_path=watchlist)
        run2 = run_sync(source="sec_edgar", settings=settings, watchlist_path=watchlist)

    assert run1.facts_upserted == 1
    assert run2.facts_upserted == 1
    with get_connection("registry_sync", settings=settings) as conn:
        rows = conn.execute(
            "SELECT val, filed_date, period_start FROM registry_sync.company_facts"
        ).fetchall()
    assert rows == [(Decimal("365000000000"), date(2024, 11, 2), None)]


def test_partial_run_watermark_safety_on_http_500_and_db_rollback(
    clean_registry_sync_db: str,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr("tenacity.nap.time.sleep", lambda _: None)
    watchlist = _write_watchlist(
        tmp_path,
        [
            ("sec_edgar", "0000320193"),
            ("sec_edgar", "0000789019"),
            ("sec_edgar", "0001652044"),
        ],
    )
    settings = _db_settings(clean_registry_sync_db)

    with respx.mock(assert_all_called=True) as mock:
        mock.get("https://data.sec.gov/api/xbrl/companyfacts/CIK0000320193.json").mock(
            return_value=httpx.Response(200, content=_edgar_fixture(320193, "Apple Inc."))
        )
        mock.get("https://data.sec.gov/api/xbrl/companyfacts/CIK0000789019.json").mock(
            return_value=httpx.Response(500, text="upstream error")
        )
        mock.get("https://data.sec.gov/api/xbrl/companyfacts/CIK0001652044.json").mock(
            return_value=httpx.Response(200, content=_edgar_fixture(1652044, "Alphabet Inc."))
        )
        summary = run_sync(source="sec_edgar", settings=settings, watchlist_path=watchlist)

    assert summary.status == "partial"
    assert summary.entities_requested == 3
    assert summary.entities_succeeded == 2
    assert summary.entities_failed == 1

    with get_connection("registry_sync", settings=settings) as conn:
        companies = conn.execute(
            "SELECT external_id FROM registry_sync.companies ORDER BY external_id"
        ).fetchall()
        watermarks = conn.execute(
            "SELECT entity_key FROM registry_sync.watermarks ORDER BY entity_key"
        ).fetchall()
        status_row = conn.execute(
            "SELECT status, entities_succeeded, entities_failed "
            "FROM registry_sync.sync_status WHERE run_id = %s",
            (summary.run_id,),
        ).fetchone()

    assert companies == [("0000320193",), ("0001652044",)]
    assert watermarks == [("0000320193",), ("0001652044",)]
    assert status_row == ("partial", 2, 1)

    # Also verify transactional rollback if _upsert_facts raises after _upsert_company
    with get_connection("registry_sync", settings=settings) as conn:
        rb_run_id = uuid4()
        insert_sync_status(
            conn,
            run_id=rb_run_id,
            source="sec_edgar",
            started_at=datetime.now(UTC),
            entities_requested=1,
            config_snapshot={},
        )

        def _boom(*_args: object, **_kwargs: object) -> int:
            raise psycopg.IntegrityError("injected failure")

        monkeypatch.setattr("registry_sync.store._upsert_facts", _boom)
        with pytest.raises(psycopg.IntegrityError):
            persist_entity_sync(
                conn,
                run_id=rb_run_id,
                target=SyncTarget(source="sec_edgar", external_id="0000789019"),
                result=FetchResult(
                    status="fetched",
                    company=CompanyRecord(
                        source="sec_edgar",
                        external_id="0000789019",
                        legal_name="Microsoft Corp",
                        normalized_name="microsoft",
                        jurisdiction="US",
                        status="active",
                        company_type=None,
                        sic_codes=None,
                        incorporation_date=None,
                        registered_country=None,
                        registered_locality=None,
                        source_url="https://data.sec.gov/api/xbrl/companyfacts/CIK0000789019.json",
                        raw_hash="d" * 64,
                        source_updated_at=None,
                    ),
                    facts=[],
                    etag=None,
                    payload_hash="d" * 64,
                    last_filed_date=None,
                    requests_made=1,
                    rate_limit_429_count=0,
                ),
                synced_at=datetime.now(UTC),
            )
        after_rb = conn.execute(
            "SELECT count(*) FROM registry_sync.companies WHERE external_id = '0000789019'"
        ).fetchone()
        wm_rb = conn.execute(
            "SELECT count(*) FROM registry_sync.watermarks WHERE entity_key = '0000789019'"
        ).fetchone()
    assert after_rb == (0,)
    assert wm_rb == (0,)


def test_partial_run_preserves_prior_watermark_when_entity_2_fails(
    clean_registry_sync_db: str,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr("tenacity.nap.time.sleep", lambda _: None)
    watchlist = _write_watchlist(
        tmp_path,
        [
            ("sec_edgar", "0000320193"),
            ("sec_edgar", "0000789019"),
            ("sec_edgar", "0001652044"),
        ],
    )
    settings = _db_settings(clean_registry_sync_db)

    body_1_v1 = _edgar_fixture(320193, "Apple Inc.")
    body_2_v1 = _edgar_fixture(789019, "Microsoft Corporation")
    body_3_v1 = _edgar_fixture(1652044, "Alphabet Inc.")
    body_1_v2 = _edgar_fixture(320193, "Apple Inc. Updated")
    body_3_v2 = _edgar_fixture(1652044, "Alphabet Inc. Updated")

    with respx.mock(assert_all_called=True) as mock:
        mock.get("https://data.sec.gov/api/xbrl/companyfacts/CIK0000320193.json").mock(
            side_effect=[
                httpx.Response(200, content=body_1_v1, headers={"ETag": '"a1"'}),
                httpx.Response(200, content=body_1_v2, headers={"ETag": '"a2"'}),
            ]
        )
        mock.get("https://data.sec.gov/api/xbrl/companyfacts/CIK0000789019.json").mock(
            side_effect=[
                httpx.Response(200, content=body_2_v1, headers={"ETag": '"m1"'}),
                httpx.Response(500),
                httpx.Response(500),
                httpx.Response(500),
                httpx.Response(500),
                httpx.Response(500),
            ]
        )
        mock.get("https://data.sec.gov/api/xbrl/companyfacts/CIK0001652044.json").mock(
            side_effect=[
                httpx.Response(200, content=body_3_v1, headers={"ETag": '"g1"'}),
                httpx.Response(200, content=body_3_v2, headers={"ETag": '"g2"'}),
            ]
        )
        run1 = run_sync(source="sec_edgar", settings=settings, watchlist_path=watchlist)
        run2 = run_sync(source="sec_edgar", settings=settings, watchlist_path=watchlist)

    assert run1.status == "completed"
    assert run2.status == "partial"
    assert run2.entities_succeeded == 2
    assert run2.entities_failed == 1

    with get_connection("registry_sync", settings=settings) as conn:
        wm_rows = conn.execute(
            "SELECT entity_key, last_etag, last_run_id FROM registry_sync.watermarks "
            "ORDER BY entity_key"
        ).fetchall()
        msft_name = conn.execute(
            "SELECT legal_name FROM registry_sync.companies WHERE external_id = '0000789019'"
        ).fetchone()

    assert wm_rows == [
        ("0000320193", '"a2"', run2.run_id),
        ("0000789019", '"m1"', run1.run_id),
        ("0001652044", '"g2"', run2.run_id),
    ]
    assert msft_name == ("Microsoft Corporation",)


def test_companies_house_429_exhaustion_aborts_remaining_ch_entities(
    clean_registry_sync_db: str,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr("tenacity.nap.time.sleep", lambda _: None)
    watchlist = _write_watchlist(
        tmp_path,
        [
            ("companies_house", "00102498"),
            ("companies_house", "00041424"),
            ("companies_house", "04366849"),
        ],
    )
    settings = _db_settings(clean_registry_sync_db)

    with respx.mock(assert_all_called=False) as mock:
        mock.get("https://api.company-information.service.gov.uk/company/00102498").mock(
            return_value=httpx.Response(200, content=_ch_fixture("00102498", "BP p.l.c."))
        )
        mock.get("https://api.company-information.service.gov.uk/company/00041424").mock(
            return_value=httpx.Response(429, headers={"Retry-After": "1"})
        )
        route3 = mock.get("https://api.company-information.service.gov.uk/company/04366849").mock(
            return_value=httpx.Response(200, content=_ch_fixture("04366849", "Shell plc"))
        )
        summary = run_sync(
            source="companies_house",
            settings=settings,
            watchlist_path=watchlist,
        )

    assert route3.call_count == 0
    assert summary.status == "partial"
    assert summary.entities_requested == 3
    assert summary.entities_succeeded == 1
    assert summary.entities_failed == 2
    assert summary.rate_limit_429_count >= 1


def test_companies_house_429_abort_preserves_sec_edgar_in_all_source_run(
    clean_registry_sync_db: str,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr("tenacity.nap.time.sleep", lambda _: None)
    watchlist = _write_watchlist(
        tmp_path,
        [
            ("companies_house", "00102498"),
            ("companies_house", "00041424"),
            ("sec_edgar", "0000320193"),
        ],
    )
    settings = _db_settings(clean_registry_sync_db)

    with respx.mock(assert_all_called=False) as mock:
        mock.get("https://api.company-information.service.gov.uk/company/00102498").mock(
            return_value=httpx.Response(429, headers={"Retry-After": "1"})
        )
        ch2 = mock.get("https://api.company-information.service.gov.uk/company/00041424").mock(
            return_value=httpx.Response(200, content=_ch_fixture("00041424", "Unilever PLC"))
        )
        sec1 = mock.get("https://data.sec.gov/api/xbrl/companyfacts/CIK0000320193.json").mock(
            return_value=httpx.Response(200, content=_edgar_fixture(320193, "Apple Inc."))
        )
        summary = run_sync(source="all", settings=settings, watchlist_path=watchlist)

    assert ch2.call_count == 0
    assert sec1.call_count == 1
    assert summary.status == "partial"
    assert summary.entities_succeeded == 1
    assert summary.entities_failed == 2

    with get_connection("registry_sync", settings=settings) as conn:
        companies = conn.execute(
            "SELECT source, external_id FROM registry_sync.companies"
        ).fetchall()
    assert companies == [("sec_edgar", "0000320193")]


def test_missing_sec_user_agent_writes_failed_sync_status_and_never_logs_secrets(
    clean_registry_sync_db: str,
    tmp_path: Path,
) -> None:
    watchlist = _write_watchlist(
        tmp_path,
        [("sec_edgar", "0000320193"), ("companies_house", "00102498")],
    )
    settings = _db_settings(
        clean_registry_sync_db,
        sec_user_agent="",
        ch_api_key="ch-top-secret-api-key-999",
    )
    log_stream = io.StringIO()
    configure_logging("registry_sync", settings, stream=log_stream)

    with respx.mock(assert_all_called=True), pytest.raises(MissingCredentialError):
        run_sync(source="all", settings=settings, watchlist_path=watchlist)

    with get_connection("registry_sync", settings=settings) as conn:
        row = conn.execute(
            "SELECT status, entities_requested, entities_failed, requests_made, error_summary, "
            "config_snapshot::text FROM registry_sync.sync_status ORDER BY started_at DESC LIMIT 1"
        ).fetchone()

    assert row is not None
    status, req_count, failed_count, http_reqs, err_summary, cfg_text = row
    assert status == "failed"
    assert req_count == 2
    assert failed_count == 2
    assert http_reqs == 0
    assert "SEC_USER_AGENT" in err_summary
    assert "ch-top-secret-api-key-999" not in err_summary
    assert "ch-top-secret-api-key-999" not in cfg_text
    assert "ch-top-secret-api-key-999" not in log_stream.getvalue()


def test_missing_api_key_writes_failed_sync_status_and_never_logs_secrets(
    clean_registry_sync_db: str,
    tmp_path: Path,
) -> None:
    watchlist = _write_watchlist(
        tmp_path,
        [("sec_edgar", "0000320193"), ("companies_house", "00102498")],
    )
    settings = _db_settings(
        clean_registry_sync_db,
        sec_user_agent="SourceTrace sec-agent-secret-token",
        ch_api_key="",
    )

    with respx.mock(assert_all_called=True), pytest.raises(MissingCredentialError):
        run_sync(source="all", settings=settings, watchlist_path=watchlist)

    with get_connection("registry_sync", settings=settings) as conn:
        row = conn.execute(
            "SELECT status, entities_requested, entities_failed, requests_made, error_summary, "
            "config_snapshot::text FROM registry_sync.sync_status ORDER BY started_at DESC LIMIT 1"
        ).fetchone()

    assert row is not None
    status, req_count, failed_count, http_reqs, err_summary, cfg_text = row
    assert status == "failed"
    assert req_count == 2
    assert failed_count == 2
    assert http_reqs == 0
    assert "COMPANIES_HOUSE_API_KEY" in err_summary
    assert "sec-agent-secret-token" not in err_summary
    assert "sec-agent-secret-token" not in cfg_text


def test_since_filter_and_dry_run(
    clean_registry_sync_db: str,
    tmp_path: Path,
) -> None:
    watchlist = _write_watchlist(tmp_path, [("sec_edgar", "0000320193")])
    settings = _db_settings(clean_registry_sync_db)
    edgar_bytes = _edgar_fixture(320193, "Apple Inc.")

    with respx.mock(assert_all_called=True) as mock:
        mock.get("https://data.sec.gov/api/xbrl/companyfacts/CIK0000320193.json").mock(
            side_effect=[
                httpx.Response(200, content=edgar_bytes),
                httpx.Response(200, content=edgar_bytes),
            ]
        )
        dry_summary = run_sync(
            source="sec_edgar",
            since=date(2024, 11, 1),
            dry_run=True,
            settings=settings,
            watchlist_path=watchlist,
        )
        with get_connection("registry_sync", settings=settings) as conn:
            dry_counts = conn.execute(
                "SELECT "
                "(SELECT count(*) FROM registry_sync.sync_status), "
                "(SELECT count(*) FROM registry_sync.companies), "
                "(SELECT count(*) FROM registry_sync.company_facts), "
                "(SELECT count(*) FROM registry_sync.watermarks), "
                "(SELECT count(*) FROM platform.pipeline_runs)"
            ).fetchone()
        assert dry_counts == (0, 0, 0, 0, 0)

        live_summary = run_sync(
            source="sec_edgar",
            since=date(2024, 11, 1),
            dry_run=False,
            settings=settings,
            watchlist_path=watchlist,
        )

    assert dry_summary.facts_upserted == 3
    assert live_summary.facts_upserted == 3
    with get_connection("registry_sync", settings=settings) as conn:
        sync_rows = conn.execute("SELECT count(*) FROM registry_sync.sync_status").fetchone()
        pipe_row = conn.execute(
            "SELECT run_id, service_name, status, metrics_json "
            "FROM platform.pipeline_runs WHERE run_id = %s",
            (live_summary.run_id,),
        ).fetchone()
        facts_rows = conn.execute("SELECT filed_date FROM registry_sync.company_facts").fetchall()
    assert sync_rows == (1,)
    assert pipe_row is not None
    assert pipe_row[0] == live_summary.run_id
    assert pipe_row[1] == "registry_sync"
    assert pipe_row[2] == "completed"
    assert pipe_row[3]["facts_upserted"] == 3
    assert len(facts_rows) == 3
    assert all(row[0] >= date(2024, 11, 1) for row in facts_rows)


def test_run_sync_finalizes_sync_status_and_pipeline_run_on_unexpected_runtime_error(
    clean_registry_sync_db: str,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    watchlist = _write_watchlist(tmp_path, [("sec_edgar", "0000320193")])
    settings = _db_settings(clean_registry_sync_db, ch_api_key="ch-secret-leak-guard")

    def _unexpected_boom(*_args: object, **_kwargs: object) -> object:
        raise RuntimeError("unexpected boom with ch-secret-leak-guard")

    monkeypatch.setattr("registry_sync.runner.persist_entity_sync", _unexpected_boom)

    with respx.mock(assert_all_called=True) as mock:
        mock.get("https://data.sec.gov/api/xbrl/companyfacts/CIK0000320193.json").mock(
            return_value=httpx.Response(200, content=_edgar_fixture(320193, "Apple Inc."))
        )
        with pytest.raises(RuntimeError, match="unexpected boom"):
            run_sync(source="sec_edgar", settings=settings, watchlist_path=watchlist)

    with get_connection("registry_sync", settings=settings) as conn:
        sync_row = conn.execute(
            "SELECT run_id, status, finished_at, entities_failed, error_summary "
            "FROM registry_sync.sync_status ORDER BY started_at DESC LIMIT 1"
        ).fetchone()
        pipe_row = conn.execute(
            "SELECT run_id, status, error_summary FROM platform.pipeline_runs "
            "WHERE service_name = 'registry_sync' ORDER BY started_at DESC LIMIT 1"
        ).fetchone()

    assert sync_row is not None
    assert pipe_row is not None
    assert sync_row[0] == pipe_row[0]
    assert sync_row[1] == "failed"
    assert sync_row[2] is not None
    assert sync_row[3] == 1
    assert "RuntimeError" in sync_row[4]
    assert "ch-secret-leak-guard" not in sync_row[4]
    assert pipe_row[1] == "failed"
    assert "RuntimeError" in pipe_row[2]
    assert "ch-secret-leak-guard" not in pipe_row[2]
