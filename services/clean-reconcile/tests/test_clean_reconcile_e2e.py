import json
from decimal import Decimal
from pathlib import Path

import pytest

from clean_reconcile.__main__ import main
from clean_reconcile.config import CleanReconcileSettings
from clean_reconcile.loader import ConservationProofError
from clean_reconcile.models import LoadedRecord, MatchDecision
from clean_reconcile.runner import run_reconcile
from llm_adapter import LLMRequest, LLMResponse, TokenUsage
from sourcetrace_platform.db import get_connection

REPO_ROOT = Path(__file__).resolve().parents[3]
FIXTURES_DIR = REPO_ROOT / "fixtures" / "messy_ledger"


def _fake_llm_tiebreaker(request: LLMRequest[MatchDecision]) -> LLMResponse[MatchDecision]:
    payload = json.loads(request.messages[1].content)
    candidates = payload["candidates"]
    selected_id = int(candidates[0]["company_id"]) if candidates else None
    decision = MatchDecision(
        selected_company_id=selected_id,
        confidence=0.91,
        rationale="Selected top registry candidate",
    )
    return LLMResponse[MatchDecision](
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
    assert len(seeded_companies) == 5
    monkeypatch.setattr("clean_reconcile.matcher.call_structured", _fake_llm_tiebreaker)

    csv_path = FIXTURES_DIR / "sample.csv"
    first = run_reconcile(csv_path, "csv", settings=clean_reconcile_env)
    second = run_reconcile(csv_path, "csv", settings=clean_reconcile_env)

    assert first.batch_id == second.batch_id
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


def test_e2e_json_fixture(
    clean_reconcile_env: CleanReconcileSettings,
    seeded_companies: list[tuple[int, str, str]],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    assert len(seeded_companies) == 5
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


def test_simulated_dropped_row_rolls_back_and_records_failed_batch(
    clean_reconcile_env: CleanReconcileSettings,
    seeded_companies: list[tuple[int, str, str]],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    assert len(seeded_companies) == 5
    monkeypatch.setattr("clean_reconcile.matcher.call_structured", _fake_llm_tiebreaker)

    def _drop_one_loaded_record(conn: object, loaded: list[LoadedRecord]) -> None:
        assert len(loaded) > 1
        # Insert one fewer row than expected to trigger SQL conservation mismatch.
        from datetime import UTC, datetime

        now = datetime.now(UTC)
        params = [
            (
                rec.record_id,
                rec.batch_id,
                rec.source_row_num,
                rec.raw_company_name,
                rec.matched_company_id,
                rec.match_method,
                rec.match_score,
                rec.amount_minor_units,
                rec.currency,
                rec.txn_date,
                rec.source_pointer,
                now,
            )
            for rec in loaded[:-1]
        ]
        with conn.cursor() as cur:  # type: ignore[attr-defined]
            cur.executemany(
                """
                INSERT INTO clean_reconcile.loaded_records (
                    record_id, batch_id, source_row_num, raw_company_name,
                    matched_company_id, match_method, match_score,
                    amount_minor_units, currency, txn_date, source_pointer, loaded_at
                ) VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s)
                """,
                params,
            )

    monkeypatch.setattr("clean_reconcile.loader._insert_loaded_records", _drop_one_loaded_record)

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


def test_cli_run_and_failure_exit_codes(
    clean_reconcile_env: CleanReconcileSettings,
    seeded_companies: list[tuple[int, str, str]],
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    assert clean_reconcile_env is not None
    assert len(seeded_companies) == 5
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
