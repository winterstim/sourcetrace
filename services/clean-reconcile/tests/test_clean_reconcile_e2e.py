import json
from dataclasses import replace
from datetime import UTC, datetime
from decimal import Decimal
from pathlib import Path
from typing import Any
from uuid import UUID

import psycopg
import pytest
import yaml

from clean_reconcile.__main__ import main
from clean_reconcile.config import CleanReconcileSettings
from clean_reconcile.loader import ConservationProofError
from clean_reconcile.models import EntityMatchDecision, LoadedRecord, RegistryEntry
from clean_reconcile.runner import run_reconcile
from clean_reconcile.schemas import (
    SCHEMA_REGISTRY,
    ColumnAliases,
    ReconciliationSchema,
    build_standard_validation_schema,
    get_schema,
    normalize_registry_label,
    register_schema,
)
from llm_adapter import LLMAdapterSettings, LLMRequest, LLMResponse, TokenUsage
from sourcetrace_platform.db import get_connection

REPO_ROOT = Path(__file__).resolve().parents[3]
FIXTURES_DIR = REPO_ROOT / "fixtures" / "messy_ledger"


def _fake_llm_tiebreaker(
    request: LLMRequest[EntityMatchDecision],
    *,
    settings: LLMAdapterSettings | None = None,
) -> LLMResponse[EntityMatchDecision]:
    del settings
    payload = json.loads(request.messages[1].content)
    candidates = payload["candidates"]
    selected_id = int(candidates[0]["entity_id"]) if candidates else None
    decision = EntityMatchDecision(
        selected_entity_id=selected_id,
        confidence=0.91,
        rationale="Selected top registry candidate",
    )
    return LLMResponse[EntityMatchDecision](
        parsed=decision,
        raw_text=decision.model_dump_json(),
        provider=request.provider,
        model=request.model,
        provider_request_id="req_e2e",
        usage=TokenUsage(
            input_tokens=40,
            output_tokens=15,
            cached_input_tokens=0,
            total_tokens=55,
            estimated_cost_usd=Decimal("0.000150"),
            pricing_version="2026-12-09",
        ),
        latency_ms=10,
        attempts=1,
        prompt_sha256="b" * 64,
    )


def test_e2e_csv_and_double_run_idempotency(
    clean_reconcile_env: CleanReconcileSettings,
    seeded_companies: list[tuple[int, str, str]],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    assert len(seeded_companies) == 10
    monkeypatch.setattr("clean_reconcile.matcher.call_structured", _fake_llm_tiebreaker)

    csv_path = FIXTURES_DIR / "sample.csv"
    first = run_reconcile(csv_path, "csv", settings=clean_reconcile_env)
    second = run_reconcile(csv_path, "csv", settings=clean_reconcile_env)

    assert first.batch_id == second.batch_id
    assert first.status == "completed"
    assert first.source_rows == 12
    assert first.loaded_rows == 6
    assert first.quarantined_rows == 6
    assert first.conservation_verified is True
    assert first.proof.model_dump(mode="json") == second.proof.model_dump(mode="json")

    with get_connection("clean_reconcile", settings=clean_reconcile_env) as conn:
        batch_row = conn.execute(
            """
            SELECT source_rows, loaded_rows, quarantined_rows, conservation_verified, status
            FROM clean_reconcile.batches
            WHERE batch_id = %s
            """,
            (first.batch_id,),
        ).fetchone()
        assert batch_row == (12, 6, 6, True, "completed")

        loaded_cnt = conn.execute(
            "SELECT COUNT(*) FROM clean_reconcile.loaded_records WHERE batch_id = %s",
            (first.batch_id,),
        ).fetchone()
        quarantined_cnt = conn.execute(
            "SELECT COUNT(*) FROM clean_reconcile.quarantined_records WHERE batch_id = %s",
            (first.batch_id,),
        ).fetchone()
        report_row = conn.execute(
            "SELECT proof_json FROM clean_reconcile.reconciliation_reports WHERE batch_id = %s",
            (first.batch_id,),
        ).fetchone()
        run_cnt = conn.execute(
            "SELECT COUNT(*) FROM platform.pipeline_runs "
            "WHERE service_name = 'clean_reconcile' AND status = 'completed'",
        ).fetchone()

        loaded_nums = {
            int(r[0])
            for r in conn.execute(
                "SELECT source_row_num FROM clean_reconcile.loaded_records WHERE batch_id = %s",
                (first.batch_id,),
            ).fetchall()
        }
        quarantined_nums = {
            int(r[0])
            for r in conn.execute(
                "SELECT source_row_num FROM clean_reconcile.quarantined_records "
                "WHERE batch_id = %s",
                (first.batch_id,),
            ).fetchall()
        }
        assert loaded_nums.isdisjoint(quarantined_nums)
        assert loaded_nums | quarantined_nums == set(range(1, first.source_rows + 1))

        assert loaded_cnt == (6,)
        assert quarantined_cnt == (6,)
        assert report_row is not None
        proof_json = report_row[0]
        assert proof_json["batch_id"] == str(first.batch_id)
        assert proof_json["source_rows"] == 12
        assert proof_json["loaded_rows"] == 6
        assert proof_json["quarantined_rows"] == 6
        assert proof_json["verified"] is True
        assert proof_json["delta"] == 0
        assert set(proof_json["match_breakdown"].keys()) == {"exact", "rapidfuzz", "llm"}
        assert run_cnt == (2,)


def test_sample_ledger_loads_rows_against_watchlist_companies(
    clean_reconcile_env: CleanReconcileSettings,
    seeded_companies: list[tuple[int, str, str]],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr("clean_reconcile.matcher.call_structured", _fake_llm_tiebreaker)
    watchlist = yaml.safe_load(
        (REPO_ROOT / "services/registry-sync/config/watchlist.yaml").read_text(encoding="utf-8")
    )
    watchlist_ids = {(e["source"], e["external_id"]) for e in watchlist["entities"]}

    result = run_reconcile(FIXTURES_DIR / "sample.csv", "csv", settings=clean_reconcile_env)
    assert result.loaded_rows == 6
    assert result.quarantine_by_reason == {
        "INVALID_AMOUNT": 1,
        "INVALID_CURRENCY": 1,
        "INVALID_DATE": 1,
        "MISSING_REQUIRED_FIELD": 1,
        "NO_REGISTRY_MATCH": 1,
        "PARSE_ERROR": 1,
    }

    with get_connection("clean_reconcile", settings=clean_reconcile_env) as conn:
        seeded = {
            (str(r[0]), str(r[1]))
            for r in conn.execute(
                "SELECT source, external_id FROM registry_sync.companies"
            ).fetchall()
        }
        loaded = conn.execute(
            """
            SELECT c.legal_name, COUNT(*)
            FROM clean_reconcile.loaded_records AS lr
            JOIN registry_sync.companies AS c ON c.id = lr.matched_company_id
            WHERE lr.batch_id = %s
            GROUP BY c.legal_name
            """,
            (result.batch_id,),
        ).fetchall()
    assert seeded == watchlist_ids
    assert dict(loaded) == {
        "Apple Inc.": 2,
        "Tesco PLC": 1,
        "Microsoft Corporation": 2,
        "Alphabet Inc.": 1,
    }


def test_e2e_json_fixture(
    clean_reconcile_env: CleanReconcileSettings,
    seeded_companies: list[tuple[int, str, str]],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    assert len(seeded_companies) == 10
    monkeypatch.setattr("clean_reconcile.matcher.call_structured", _fake_llm_tiebreaker)

    result = run_reconcile(FIXTURES_DIR / "sample.json", "json", settings=clean_reconcile_env)
    assert result.source_rows == 10
    assert result.loaded_rows == 5
    assert result.quarantined_rows == 5
    assert result.conservation_verified is True
    assert result.quarantine_by_reason == {
        "INVALID_DATE": 1,
        "MISSING_REQUIRED_FIELD": 1,
        "NO_REGISTRY_MATCH": 1,
        "PARSE_ERROR": 1,
        "SCHEMA_TYPE_ERROR": 1,
    }

    with get_connection("clean_reconcile", settings=clean_reconcile_env) as conn:
        loaded_nums = {
            int(r[0])
            for r in conn.execute(
                "SELECT source_row_num FROM clean_reconcile.loaded_records WHERE batch_id = %s",
                (result.batch_id,),
            ).fetchall()
        }
        quarantined_nums = {
            int(r[0])
            for r in conn.execute(
                "SELECT source_row_num FROM clean_reconcile.quarantined_records "
                "WHERE batch_id = %s",
                (result.batch_id,),
            ).fetchall()
        }
        assert loaded_nums.isdisjoint(quarantined_nums)
        assert loaded_nums | quarantined_nums == set(range(1, result.source_rows + 1))


def test_e2e_all_rows_quarantined_marks_partial(
    clean_reconcile_env: CleanReconcileSettings,
    seeded_companies: list[tuple[int, str, str]],
    tmp_path: Path,
) -> None:
    assert len(seeded_companies) == 10
    csv_path = tmp_path / "all_quarantined.csv"
    csv_path.write_text(
        "\n".join(
            [
                "company_name,txn_date,amount,currency",
                "Unknown Quantum Corp,2026-01-05,100.00,USD",
                "Another Unmatched Org,2026-01-06,200.00,USD",
            ]
        ),
        encoding="utf-8",
    )

    result = run_reconcile(csv_path, "csv", settings=clean_reconcile_env)
    assert result.source_rows == 2
    assert result.loaded_rows == 0
    assert result.quarantined_rows == 2
    assert result.conservation_verified is True
    assert result.status == "partial"

    with get_connection("clean_reconcile", settings=clean_reconcile_env) as conn:
        batch_row = conn.execute(
            "SELECT status, conservation_verified, loaded_rows, quarantined_rows "
            "FROM clean_reconcile.batches WHERE batch_id = %s",
            (result.batch_id,),
        ).fetchone()
        pipe_row = conn.execute(
            "SELECT status FROM platform.pipeline_runs WHERE run_id = %s",
            (result.run_id,),
        ).fetchone()
    assert batch_row == ("partial", True, 0, 2)
    assert pipe_row == ("partial",)


def test_runner_releases_db_connection_before_llm_reconciliation(
    clean_reconcile_env: CleanReconcileSettings,
    seeded_companies: list[tuple[int, str, str]],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    assert len(seeded_companies) == 10
    active_db_connections = 0
    observed_during_llm: list[int] = []

    from clean_reconcile import runner as runner_mod

    orig_get_conn = runner_mod.get_connection

    class _CountingConnCtx:
        def __init__(self, inner: Any) -> None:
            self._inner = inner

        def __enter__(self) -> Any:
            nonlocal active_db_connections
            active_db_connections += 1
            return self._inner.__enter__()

        def __exit__(self, exc_type: Any, exc_val: Any, exc_tb: Any) -> Any:
            nonlocal active_db_connections
            try:
                return self._inner.__exit__(exc_type, exc_val, exc_tb)
            finally:
                active_db_connections -= 1

    def _counting_get_connection(service_name: str, **kwargs: Any) -> Any:
        return _CountingConnCtx(orig_get_conn(service_name, **kwargs))

    def _recording_llm(
        request: LLMRequest[EntityMatchDecision],
        *,
        settings: LLMAdapterSettings | None = None,
    ) -> LLMResponse[EntityMatchDecision]:
        observed_during_llm.append(active_db_connections)
        return _fake_llm_tiebreaker(request, settings=settings)

    monkeypatch.setattr("clean_reconcile.runner.get_connection", _counting_get_connection)
    monkeypatch.setattr("clean_reconcile.matcher.call_structured", _recording_llm)

    result = run_reconcile(FIXTURES_DIR / "sample.csv", "csv", settings=clean_reconcile_env)
    assert result.loaded_rows == 6
    assert observed_during_llm
    assert all(count == 0 for count in observed_during_llm)


def test_simulated_dropped_row_rolls_back_and_records_failed_batch(
    clean_reconcile_env: CleanReconcileSettings,
    seeded_companies: list[tuple[int, str, str]],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    assert len(seeded_companies) == 10
    monkeypatch.setattr("clean_reconcile.matcher.call_structured", _fake_llm_tiebreaker)

    base_schema = get_schema("company_ledger")

    def _drop_one_loaded_record(
        conn: psycopg.Connection[Any],
        batch_id: UUID,
        run_id: UUID,
        loaded: list[LoadedRecord],
    ) -> None:
        assert len(loaded) > 1
        base_schema.write_loaded_records(conn, batch_id, run_id, loaded[:-1])

    patched_schema = replace(base_schema, write_loaded_records=_drop_one_loaded_record)
    monkeypatch.setitem(SCHEMA_REGISTRY, "company_ledger", patched_schema)

    with pytest.raises(ConservationProofError, match="Layer 3 SQL conservation failed"):
        run_reconcile(FIXTURES_DIR / "sample.csv", "csv", settings=clean_reconcile_env)

    with get_connection("clean_reconcile", settings=clean_reconcile_env) as conn:
        batch_row = conn.execute(
            "SELECT status, conservation_verified, loaded_rows, quarantined_rows "
            "FROM clean_reconcile.batches"
        ).fetchone()
        loaded_cnt = conn.execute("SELECT COUNT(*) FROM clean_reconcile.loaded_records").fetchone()
        quarantined_cnt = conn.execute(
            "SELECT COUNT(*) FROM clean_reconcile.quarantined_records"
        ).fetchone()
        report_cnt = conn.execute(
            "SELECT COUNT(*) FROM clean_reconcile.reconciliation_reports"
        ).fetchone()

        assert batch_row == ("failed", False, 0, 0)
        assert loaded_cnt == (0,)
        assert quarantined_cnt == (0,)
        assert report_cnt == (0,)


def test_custom_non_company_instrument_schema_reconciles_without_core_changes(
    clean_reconcile_env: CleanReconcileSettings,
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    with (
        get_connection("clean_reconcile", settings=clean_reconcile_env) as conn,
        conn.transaction(),
    ):
        conn.execute(
            """
            CREATE TABLE clean_reconcile.instrument_registry (
                id BIGINT PRIMARY KEY,
                instrument_name TEXT NOT NULL,
                normalized_name TEXT NOT NULL,
                asset_class TEXT NOT NULL
            )
            """
        )
        conn.execute(
            """
            INSERT INTO clean_reconcile.instrument_registry
                (id, instrument_name, normalized_name, asset_class)
            VALUES
                (101, 'US Treasury 10Y Note', 'us treasury 10y note', 'rates'),
                (102, 'S&P 500 E-Mini Future', 's and p 500 e mini future', 'equity')
            """
        )
        conn.execute(
            """
            CREATE TABLE clean_reconcile.instrument_loaded (
                record_id UUID PRIMARY KEY,
                batch_id UUID NOT NULL
                    REFERENCES clean_reconcile.batches(batch_id) ON DELETE CASCADE,
                source_row_num INT NOT NULL,
                raw_label TEXT NOT NULL,
                matched_entity_id BIGINT NOT NULL
                    REFERENCES clean_reconcile.instrument_registry(id),
                match_method TEXT NOT NULL,
                match_score NUMERIC(5, 2) NOT NULL,
                amount_minor_units BIGINT NOT NULL,
                currency CHAR(3) NOT NULL,
                txn_date DATE NOT NULL,
                source_pointer TEXT NOT NULL,
                loaded_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
                UNIQUE (batch_id, source_row_num)
            )
            """
        )

    instrument_suffixes = frozenset({"note", "future", "bond"})

    def _fetch_instruments(conn: psycopg.Connection[Any]) -> list[RegistryEntry]:
        rows = conn.execute(
            """
            SELECT id, instrument_name, normalized_name, asset_class
            FROM clean_reconcile.instrument_registry
            ORDER BY id
            """
        ).fetchall()
        if not conn.autocommit:
            conn.commit()
        return [
            RegistryEntry(
                entity_id=int(r[0]),
                canonical_name=str(r[1]),
                normalized_name=str(r[2]),
                context=str(r[3]),
            )
            for r in rows
        ]

    def _write_instruments(
        conn: psycopg.Connection[Any],
        batch_id: UUID,
        run_id: UUID,
        records: list[LoadedRecord],
    ) -> None:
        del batch_id, run_id
        if not records:
            return
        now = datetime.now(UTC)
        params = [
            (
                rec.record_id,
                rec.batch_id,
                rec.source_row_num,
                rec.raw_label,
                rec.matched_entity_id,
                rec.match_method,
                rec.match_score,
                rec.amount_minor_units,
                rec.currency,
                rec.txn_date,
                rec.source_pointer,
                now,
            )
            for rec in records
        ]
        with conn.cursor() as cur:
            cur.executemany(
                """
                INSERT INTO clean_reconcile.instrument_loaded (
                    record_id, batch_id, source_row_num, raw_label,
                    matched_entity_id, match_method, match_score,
                    amount_minor_units, currency, txn_date, source_pointer, loaded_at
                ) VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s)
                """,
                params,
            )

    instrument_schema = ReconciliationSchema(
        name="instrument",
        column_aliases=ColumnAliases(
            label=("instrument_name", "ticker"),
            txn_date=("trade_date",),
            amount=("notional",),
            currency=("ccy",),
        ),
        strip_suffixes=instrument_suffixes,
        normalize_name=lambda raw: normalize_registry_label(
            raw,
            strip_suffixes=instrument_suffixes,
        ),
        build_validation_schema=build_standard_validation_schema,
        tie_breaker_system_prompt="Match financial instrument raw_label to candidates.",
        fetch_registry_entries=_fetch_instruments,
        write_loaded_records=_write_instruments,
        loaded_table_name="clean_reconcile.instrument_loaded",
    )
    monkeypatch.setitem(SCHEMA_REGISTRY, "instrument", instrument_schema)
    register_schema(instrument_schema)

    csv_path = tmp_path / "instruments.csv"
    csv_path.write_text(
        "\n".join(
            [
                "instrument_name,trade_date,notional,ccy",
                'US Treasury 10Y Bond,2026-01-10,"150,25",USD',
                "Unknown Synthetic Swap,2026-01-11,500.00,EUR",
            ]
        ),
        encoding="utf-8",
    )

    result = run_reconcile(
        csv_path,
        "csv",
        settings=clean_reconcile_env,
        schema_name="instrument",
    )
    assert result.status == "completed"
    assert result.source_rows == 2
    assert result.loaded_rows == 1
    assert result.quarantined_rows == 1
    assert result.conservation_verified is True
    assert result.match_breakdown.exact == 1
    assert result.quarantine_by_reason == {"NO_REGISTRY_MATCH": 1}

    with get_connection("clean_reconcile", settings=clean_reconcile_env) as conn:
        loaded_rows = conn.execute(
            "SELECT raw_label, matched_entity_id, amount_minor_units "
            "FROM clean_reconcile.instrument_loaded WHERE batch_id = %s",
            (result.batch_id,),
        ).fetchall()
    assert loaded_rows == [("US Treasury 10Y Bond", 101, 15025)]


def test_cli_run_and_failure_exit_codes(
    clean_reconcile_env: CleanReconcileSettings,
    seeded_companies: list[tuple[int, str, str]],
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    assert clean_reconcile_env is not None
    assert len(seeded_companies) == 10
    monkeypatch.setattr("clean_reconcile.matcher.call_structured", _fake_llm_tiebreaker)

    rc = main(["run", "--input", str(FIXTURES_DIR / "sample.csv"), "--format", "csv"])
    assert rc == 0
    out = json.loads(capsys.readouterr().out)
    assert out["conservation_verified"] is True
    assert out["source_rows"] == 12

    empty_csv = tmp_path / "empty.csv"
    empty_csv.write_bytes(b"")
    rc_fail = main(["run", "--input", str(empty_csv), "--format", "csv"])
    assert rc_fail == 1
    err_out = json.loads(capsys.readouterr().err)
    assert err_out["status"] == "failed"
