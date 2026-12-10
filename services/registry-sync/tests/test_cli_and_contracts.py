import json
import subprocess
import sys
from datetime import UTC, datetime
from uuid import uuid4

import httpx
import psycopg
import pytest
import respx
from pydantic import SecretStr

from registry_sync.__main__ import main
from registry_sync.config import RegistrySyncSettings
from registry_sync.sources import SOURCE_REGISTRY, SourceHandler, get_source_handler
from sourcetrace_platform.db import get_connection


def _edgar_payload(cik: int, name: str) -> bytes:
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
                                    "val": 1000,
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


def test_cli_help_and_successful_sync_tracks_pipeline_runs(
    clean_registry_sync_db: str,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    help_proc = subprocess.run(
        [sys.executable, "-m", "registry_sync", "sync", "--help"],
        capture_output=True,
        text=True,
        check=False,
    )
    assert help_proc.returncode == 0
    assert "--source" in help_proc.stdout
    assert "--strict" in help_proc.stdout

    monkeypatch.setenv("SEC_USER_AGENT", "SourceTrace cli-secret-agent")
    monkeypatch.setenv("COMPANIES_HOUSE_API_KEY", "")

    with respx.mock(assert_all_called=True) as mock:
        mock.get("https://data.sec.gov/api/xbrl/companyfacts/CIK0000320193.json").mock(
            return_value=httpx.Response(200, content=_edgar_payload(320193, "Apple Inc."))
        )
        rc = main(["sync", "--source", "sec_edgar", "--cik", "320193"])

    assert rc == 0
    out = json.loads(capsys.readouterr().out)
    assert out["status"] == "completed"
    assert out["entities_succeeded"] == 1
    assert out["facts_upserted"] == 1
    assert "cli-secret-agent" not in json.dumps(out)

    settings = RegistrySyncSettings(_env_file=None, database_url=SecretStr(clean_registry_sync_db))
    with get_connection("registry_sync", settings=settings) as conn:
        run_row = conn.execute(
            "SELECT run_id, service_name, status, metrics_json "
            "FROM platform.pipeline_runs WHERE service_name = 'registry_sync' "
            "ORDER BY started_at DESC LIMIT 1"
        ).fetchone()
        sync_row = conn.execute(
            "SELECT run_id, status FROM registry_sync.sync_status ORDER BY started_at DESC LIMIT 1"
        ).fetchone()

    assert run_row is not None
    assert sync_row is not None
    assert run_row[0] == sync_row[0]
    assert run_row[1] == "registry_sync"
    assert run_row[2] == "completed"
    assert sync_row[1] == "completed"
    assert run_row[3]["entities_succeeded"] == 1


def test_cli_strict_vs_non_strict_on_partial_and_missing_key(
    clean_registry_sync_db: str,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    monkeypatch.setattr("tenacity.nap.time.sleep", lambda _: None)
    monkeypatch.setenv("SEC_USER_AGENT", "SourceTrace strict-test@example.com")

    with respx.mock(assert_all_called=True) as mock:
        mock.get("https://data.sec.gov/api/xbrl/companyfacts/CIK0000320193.json").mock(
            side_effect=[
                httpx.Response(200, content=_edgar_payload(320193, "Apple Inc.")),
                httpx.Response(200, content=_edgar_payload(320193, "Apple Inc.")),
            ]
        )
        mock.get("https://data.sec.gov/api/xbrl/companyfacts/CIK0000789019.json").mock(
            side_effect=[
                httpx.Response(500),
                httpx.Response(500),
                httpx.Response(500),
                httpx.Response(500),
                httpx.Response(500),
                httpx.Response(500),
                httpx.Response(500),
                httpx.Response(500),
                httpx.Response(500),
                httpx.Response(500),
            ]
        )
        rc_nonstrict = main(["sync", "--source", "sec_edgar", "--cik", "320193", "--cik", "789019"])
        rc_strict = main(
            ["sync", "--source", "sec_edgar", "--cik", "320193", "--cik", "789019", "--strict"]
        )

    assert rc_nonstrict == 0
    assert rc_strict == 1
    capsys.readouterr()

    settings = RegistrySyncSettings(_env_file=None, database_url=SecretStr(clean_registry_sync_db))
    with get_connection("registry_sync", settings=settings) as conn:
        strict_sync = conn.execute(
            "SELECT status FROM registry_sync.sync_status ORDER BY started_at DESC LIMIT 1"
        ).fetchone()
        strict_pipe = conn.execute(
            "SELECT status FROM platform.pipeline_runs WHERE service_name = 'registry_sync' "
            "ORDER BY started_at DESC LIMIT 1"
        ).fetchone()
    assert strict_sync == ("partial",)
    assert strict_pipe == ("partial",)

    # Missing CH key fails fast with non-zero exit code and no secret leak
    monkeypatch.setenv("COMPANIES_HOUSE_API_KEY", "")
    rc_missing = main(["sync", "--source", "companies_house", "--company-number", "00102498"])
    assert rc_missing == 1
    err_out = capsys.readouterr().err
    assert "COMPANIES_HOUSE_API_KEY" in err_out
    assert "strict-test@example.com" not in err_out

    # Missing SEC_USER_AGENT fails fast with non-zero exit code and no CH secret leak
    monkeypatch.setenv("SEC_USER_AGENT", "")
    monkeypatch.setenv("COMPANIES_HOUSE_API_KEY", "ch-cli-secret-999")
    rc_missing_sec = main(["sync", "--source", "sec_edgar", "--cik", "320193"])
    assert rc_missing_sec == 1
    sec_err_out = capsys.readouterr().err
    assert "SEC_USER_AGENT" in sec_err_out
    assert "ch-cli-secret-999" not in sec_err_out

    with get_connection("registry_sync", settings=settings) as conn:
        last_sync = conn.execute(
            "SELECT status, error_summary FROM registry_sync.sync_status "
            "ORDER BY started_at DESC LIMIT 1"
        ).fetchone()
        last_pipe = conn.execute(
            "SELECT status, error_summary FROM platform.pipeline_runs "
            "WHERE service_name = 'registry_sync' ORDER BY started_at DESC LIMIT 1"
        ).fetchone()
    assert last_sync is not None and last_sync[0] == "failed"
    assert "ch-cli-secret-999" not in (last_sync[1] or "")
    assert last_pipe is not None and last_pipe[0] == "failed"
    assert "ch-cli-secret-999" not in (last_pipe[1] or "")


def test_cli_dry_run_and_invalid_since_argument(
    clean_registry_sync_db: str,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    with pytest.raises(SystemExit) as exc_info:
        main(["sync", "--since", "2024/01/01"])
    assert exc_info.value.code == 2
    capsys.readouterr()

    monkeypatch.setenv("SEC_USER_AGENT", "SourceTrace dryrun@example.com")
    with respx.mock(assert_all_called=True) as mock:
        mock.get("https://data.sec.gov/api/xbrl/companyfacts/CIK0000320193.json").mock(
            return_value=httpx.Response(200, content=_edgar_payload(320193, "Apple Inc."))
        )
        rc = main(["sync", "--source", "sec_edgar", "--cik", "320193", "--dry-run"])

    assert rc == 0
    out = json.loads(capsys.readouterr().out)
    assert out["dry_run"] is True
    assert out["status"] == "completed"
    assert out["facts_upserted"] == 1

    settings = RegistrySyncSettings(_env_file=None, database_url=SecretStr(clean_registry_sync_db))
    with get_connection("registry_sync", settings=settings) as conn:
        counts = conn.execute(
            "SELECT (SELECT count(*) FROM registry_sync.companies), "
            "(SELECT count(*) FROM registry_sync.sync_status), "
            "(SELECT count(*) FROM platform.pipeline_runs)"
        ).fetchone()
    assert counts == (0, 0, 0)


def test_contract_registry_sync_postgres_schema(clean_registry_sync_db: str) -> None:
    settings = RegistrySyncSettings(_env_file=None, database_url=SecretStr(clean_registry_sync_db))
    with get_connection("registry_sync", settings=settings) as conn:

        def _cols(table_name: str) -> set[str]:
            rows = conn.execute(
                """
                SELECT column_name
                FROM information_schema.columns
                WHERE table_schema = 'registry_sync' AND table_name = %s
                """,
                (table_name,),
            ).fetchall()
            return {r[0] for r in rows}

        companies_cols = _cols("companies")
        assert {
            "id",
            "source",
            "external_id",
            "legal_name",
            "normalized_name",
            "jurisdiction",
            "status",
            "company_type",
            "sic_codes",
            "incorporation_date",
            "registered_country",
            "registered_locality",
            "source_url",
            "raw_hash",
            "source_updated_at",
            "synced_at",
            "last_run_id",
        }.issubset(companies_cols)
        for forbidden_pii in (
            "address_line_1",
            "address_line_2",
            "postal_code",
            "officer_name",
            "date_of_birth",
            "email",
        ):
            assert forbidden_pii not in companies_cols

        facts_cols = _cols("company_facts")
        assert {
            "id",
            "company_id",
            "taxonomy",
            "concept",
            "unit",
            "val",
            "accn",
            "form",
            "filed_date",
            "period_start",
            "period_end",
            "fiscal_year",
            "fiscal_period",
            "source_url",
            "synced_at",
        }.issubset(facts_cols)

        watermarks_cols = _cols("watermarks")
        assert {
            "source",
            "entity_key",
            "last_filed_date",
            "last_etag",
            "last_payload_hash",
            "last_synced_at",
            "last_run_id",
        }.issubset(watermarks_cols)

        sync_status_cols = _cols("sync_status")
        assert {
            "run_id",
            "source",
            "status",
            "started_at",
            "finished_at",
            "entities_requested",
            "entities_succeeded",
            "entities_skipped_unchanged",
            "entities_failed",
            "facts_upserted",
            "requests_made",
            "rate_limit_429_count",
            "error_summary",
            "config_snapshot",
        }.issubset(sync_status_cols)

        idx = conn.execute(
            """
            SELECT indexname FROM pg_indexes
            WHERE schemaname = 'registry_sync' AND tablename = 'companies'
              AND indexname = 'idx_registry_sync_companies_normalized_name'
            """
        ).fetchone()
        assert idx == ("idx_registry_sync_companies_normalized_name",)

        nulls_not_distinct_idx = conn.execute(
            """
            SELECT i.indisunique, i.indnullsnotdistinct
            FROM pg_index i
            JOIN pg_class t ON t.oid = i.indrelid
            JOIN pg_namespace n ON n.oid = t.relnamespace
            WHERE n.nspname = 'registry_sync'
              AND t.relname = 'company_facts'
              AND i.indisunique
              AND NOT i.indisprimary
            """
        ).fetchone()
        assert nulls_not_distinct_idx == (True, True)

        # Enforce CHECK and UNIQUE NULLS NOT DISTINCT constraints directly on Postgres
        run_id = uuid4()
        now = datetime.now(UTC)
        with pytest.raises(psycopg.errors.CheckViolation), conn.transaction():
            conn.execute(
                """
                INSERT INTO registry_sync.sync_status (
                    run_id, source, status, started_at, finished_at,
                    entities_requested, entities_succeeded, entities_skipped_unchanged,
                    entities_failed, facts_upserted, requests_made, rate_limit_429_count,
                    error_summary, config_snapshot
                )
                VALUES (
                    %s, 'sec_edgar', 'bogus_status', %s, NULL,
                    1, 0, 0, 0, 0, 0, 0, NULL, '{}'::jsonb
                )
                """,
                (run_id, now),
            )

        with conn.transaction():
            conn.execute(
                """
                INSERT INTO registry_sync.sync_status (
                    run_id, source, status, started_at, finished_at,
                    entities_requested, entities_succeeded, entities_skipped_unchanged,
                    entities_failed, facts_upserted, requests_made, rate_limit_429_count,
                    error_summary, config_snapshot
                )
                VALUES (
                    %s, 'sec_edgar', 'running', %s, NULL,
                    1, 0, 0, 0, 0, 0, 0, NULL, '{}'::jsonb
                )
                """,
                (run_id, now),
            )

        with pytest.raises(psycopg.errors.CheckViolation), conn.transaction():
            conn.execute(
                """
                INSERT INTO registry_sync.companies (
                    source, external_id, legal_name, normalized_name, jurisdiction,
                    status, source_url, raw_hash, synced_at, last_run_id
                )
                VALUES (
                    'unknown_registry', '1', 'Bad Corp', 'bad', 'US',
                    'active', 'https://example.com', repeat('a', 64), %s, %s
                )
                """,
                (now, run_id),
            )

        with pytest.raises(psycopg.errors.CheckViolation), conn.transaction():
            conn.execute(
                """
                INSERT INTO registry_sync.companies (
                    source, external_id, legal_name, normalized_name, jurisdiction,
                    status, source_url, raw_hash, synced_at, last_run_id
                )
                VALUES (
                    'sec_edgar', '0000320193', 'Apple Inc.', 'apple', 'FR',
                    'active', 'https://data.sec.gov/test', repeat('a', 64), %s, %s
                )
                """,
                (now, run_id),
            )

        company_row = conn.execute(
            """
            INSERT INTO registry_sync.companies (
                source, external_id, legal_name, normalized_name, jurisdiction,
                status, source_url, raw_hash, synced_at, last_run_id
            )
            VALUES (
                'sec_edgar', '0000320193', 'Apple Inc.', 'apple', 'US',
                'active', 'https://data.sec.gov/test', repeat('a', 64), %s, %s
            )
            RETURNING id
            """,
            (now, run_id),
        ).fetchone()
        assert company_row is not None
        company_id = company_row[0]
        conn.commit()

        conn.execute(
            """
            INSERT INTO registry_sync.company_facts (
                company_id, taxonomy, concept, unit, val, accn, form,
                filed_date, period_start, period_end, fiscal_year,
                fiscal_period, source_url, synced_at
            )
            VALUES (
                %s, 'us-gaap', 'Assets', 'USD', 100, '0000320193-24-000123', '10-K',
                '2024-11-01', NULL, '2024-09-28', 2024, 'FY', 'https://data.sec.gov/test', %s
            )
            """,
            (company_id, now),
        )
        conn.commit()

        with pytest.raises(psycopg.errors.UniqueViolation), conn.transaction():
            conn.execute(
                """
                INSERT INTO registry_sync.company_facts (
                    company_id, taxonomy, concept, unit, val, accn, form,
                    filed_date, period_start, period_end, fiscal_year,
                    fiscal_period, source_url, synced_at
                )
                VALUES (
                    %s, 'us-gaap', 'Assets', 'USD', 200, '0000320193-24-000123', '10-K',
                    '2024-11-01', NULL, '2024-09-28', 2024, 'FY', 'https://data.sec.gov/test', %s
                )
                """,
                (company_id, now),
            )


def test_contract_source_registry_extensibility(monkeypatch: pytest.MonkeyPatch) -> None:
    assert set(SOURCE_REGISTRY.keys()) == {"sec_edgar", "companies_house"}
    for name, handler in SOURCE_REGISTRY.items():
        assert isinstance(handler, SourceHandler)
        assert handler.name == name
        assert callable(handler.validate_credentials)
        assert callable(handler.build_client)
        assert callable(handler.fetch_entity)
        assert get_source_handler(name) is handler

    with pytest.raises(KeyError):
        get_source_handler("nonexistent_source")  # type: ignore[arg-type]

    custom_handler = SourceHandler(
        name="sec_edgar",
        validate_credentials=SOURCE_REGISTRY["sec_edgar"].validate_credentials,
        build_client=SOURCE_REGISTRY["sec_edgar"].build_client,
        fetch_entity=SOURCE_REGISTRY["sec_edgar"].fetch_entity,
    )
    extended_registry = {**SOURCE_REGISTRY, "custom_registry": custom_handler}
    monkeypatch.setattr("registry_sync.sources.SOURCE_REGISTRY", extended_registry)
    assert get_source_handler("custom_registry") is custom_handler  # type: ignore[arg-type]
