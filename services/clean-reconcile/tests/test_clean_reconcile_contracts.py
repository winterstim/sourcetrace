import json
from datetime import UTC, date, datetime
from decimal import Decimal
from uuid import uuid4

import psycopg
import pytest
from pydantic import SecretStr, ValidationError

from clean_reconcile.config import CleanReconcileSettings
from clean_reconcile.matcher import reconcile_rows
from clean_reconcile.models import MatchDecision, RegistryEntry, ValidatedRow
from llm_adapter import LLMRequest, LLMResponse, TokenUsage
from sourcetrace_platform.db import get_connection


def test_contract_clean_reconcile_tables_and_columns(
    clean_reconcile_env: CleanReconcileSettings,
) -> None:
    expected_columns: dict[str, set[str]] = {
        "batches": {
            "batch_id",
            "run_id",
            "source_uri",
            "source_format",
            "source_sha256",
            "schema_version",
            "source_rows",
            "loaded_rows",
            "quarantined_rows",
            "conservation_verified",
            "status",
            "started_at",
            "finished_at",
        },
        "loaded_records": {
            "record_id",
            "batch_id",
            "source_row_num",
            "raw_company_name",
            "matched_company_id",
            "match_method",
            "match_score",
            "amount_minor_units",
            "currency",
            "txn_date",
            "source_pointer",
            "loaded_at",
        },
        "quarantined_records": {
            "quarantine_id",
            "batch_id",
            "source_row_num",
            "reason_code",
            "reason_detail",
            "raw_payload",
            "quarantined_at",
        },
        "reconciliation_reports": {
            "batch_id",
            "proof_json",
            "created_at",
        },
    }

    with get_connection("clean_reconcile", settings=clean_reconcile_env) as conn:
        for table, expected in expected_columns.items():
            rows = conn.execute(
                """
                SELECT column_name
                FROM information_schema.columns
                WHERE table_schema = 'clean_reconcile' AND table_name = %s
                """,
                (table,),
            ).fetchall()
            actual = {str(r[0]) for r in rows}
            assert expected.issubset(actual), f"Missing columns in {table}: {expected - actual}"


def test_contract_unique_fk_and_check_constraints(
    clean_reconcile_env: CleanReconcileSettings,
    seeded_companies: list[tuple[int, str, str]],
) -> None:
    assert len(seeded_companies) >= 1
    batch_id = uuid4()
    run_id = uuid4()
    now = datetime.now(UTC)

    with get_connection("clean_reconcile", settings=clean_reconcile_env) as conn:
        # Invalid source_format violates CHECK constraint.
        with pytest.raises(psycopg.errors.CheckViolation):
            conn.execute(
                """
                INSERT INTO clean_reconcile.batches (
                    batch_id, run_id, source_uri, source_format, source_sha256,
                    schema_version, source_rows, loaded_rows, quarantined_rows,
                    conservation_verified, status, started_at
                ) VALUES (%s, %s, 'x.xml', 'xml', %s, 'v1', 1, 0, 0, false, 'running', %s)
                """,
                (batch_id, run_id, "a" * 64, now),
            )
        conn.rollback()

        # Insert valid parent batch.
        conn.execute(
            """
            INSERT INTO clean_reconcile.batches (
                batch_id, run_id, source_uri, source_format, source_sha256,
                schema_version, source_rows, loaded_rows, quarantined_rows,
                conservation_verified, status, started_at
            ) VALUES (%s, %s, 'x.csv', 'csv', %s, 'v1', 2, 1, 1, true, 'completed', %s)
            """,
            (batch_id, run_id, "a" * 64, now),
        )
        conn.commit()

        # FK violation on unknown matched_company_id.
        with pytest.raises(psycopg.errors.ForeignKeyViolation):
            conn.execute(
                """
                INSERT INTO clean_reconcile.loaded_records (
                    record_id, batch_id, source_row_num, raw_company_name,
                    matched_company_id, match_method, match_score,
                    amount_minor_units, currency, txn_date, source_pointer, loaded_at
                ) VALUES (
                    %s, %s, 1, 'Ghost Co', 999999, 'exact', 100.00, 100, 'USD', %s, 'row:1', %s
                )
                """,
                (uuid4(), batch_id, date(2026, 1, 5), now),
            )
        conn.rollback()

        # UNIQUE(batch_id, source_row_num) on loaded_records.
        conn.execute(
            """
            INSERT INTO clean_reconcile.loaded_records (
                record_id, batch_id, source_row_num, raw_company_name,
                matched_company_id, match_method, match_score,
                amount_minor_units, currency, txn_date, source_pointer, loaded_at
            ) VALUES (
                %s, %s, 1, 'Northwind Trading Inc.', 1, 'exact', 100.00, 100, 'USD', %s, 'row:1', %s
            )
            """,
            (uuid4(), batch_id, date(2026, 1, 5), now),
        )
        conn.commit()
        with pytest.raises(psycopg.errors.UniqueViolation):
            conn.execute(
                """
                INSERT INTO clean_reconcile.loaded_records (
                    record_id, batch_id, source_row_num, raw_company_name,
                    matched_company_id, match_method, match_score,
                    amount_minor_units, currency, txn_date, source_pointer, loaded_at
                ) VALUES (
                    %s, %s, 1, 'Northwind Trading Inc.', 1, 'exact', 100.00,
                    100, 'USD', %s, 'row:1', %s
                )
                """,
                (uuid4(), batch_id, date(2026, 1, 5), now),
            )
        conn.rollback()

        # UNIQUE(batch_id, source_row_num) on quarantined_records.
        conn.execute(
            """
            INSERT INTO clean_reconcile.quarantined_records (
                quarantine_id, batch_id, source_row_num, reason_code,
                reason_detail, raw_payload, quarantined_at
            ) VALUES (%s, %s, 2, 'INVALID_DATE', 'bad date', '{}'::jsonb, %s)
            """,
            (uuid4(), batch_id, now),
        )
        conn.commit()
        with pytest.raises(psycopg.errors.UniqueViolation):
            conn.execute(
                """
                INSERT INTO clean_reconcile.quarantined_records (
                    quarantine_id, batch_id, source_row_num, reason_code,
                    reason_detail, raw_payload, quarantined_at
                ) VALUES (%s, %s, 2, 'INVALID_DATE', 'dup row', '{}'::jsonb, %s)
                """,
                (uuid4(), batch_id, now),
            )
        conn.rollback()


def test_contract_match_decision_and_zero_pii_llm_payload(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # MatchDecision forbids extra fields and enforces confidence bounds.
    with pytest.raises(ValidationError):
        MatchDecision.model_validate(
            {
                "selected_company_id": 1,
                "confidence": 1.5,
                "rationale": "out of bounds",
            }
        )
    with pytest.raises(ValidationError):
        MatchDecision.model_validate(
            {
                "selected_company_id": 1,
                "confidence": 0.9,
                "rationale": "ok",
                "extra_field": "forbidden",
            }
        )

    captured_requests: list[LLMRequest[MatchDecision]] = []

    def _fake_call(request: LLMRequest[MatchDecision]) -> LLMResponse[MatchDecision]:
        captured_requests.append(request)
        decision = MatchDecision(
            selected_company_id=4,
            confidence=0.90,
            rationale="Best match",
        )
        return LLMResponse[MatchDecision](
            parsed=decision,
            raw_text=decision.model_dump_json(),
            provider=request.provider,
            model=request.model,
            provider_request_id="req_contract",
            usage=TokenUsage(
                input_tokens=40,
                output_tokens=10,
                cached_input_tokens=0,
                total_tokens=50,
                estimated_cost_usd=Decimal("0.000100"),
                pricing_version="2026-12-09",
            ),
            latency_ms=5,
            attempts=1,
            prompt_sha256="c" * 64,
        )

    monkeypatch.setattr("clean_reconcile.matcher.call_structured", _fake_call)

    row_with_pii_in_raw = ValidatedRow(
        source_row_num=1,
        raw_company_name="Pinnacle Cloud",
        amount_minor_units=10000,
        currency="USD",
        txn_date=date(2026, 1, 5),
        source_pointer="row:1",
        raw_payload={
            "company_name": "Pinnacle Cloud",
            "contact_name": "Jane Doe",
            "email": "jane.doe@example.com",
            "phone": "+1-555-0199",
            "address_line_1": "123 Secret St",
        },
    )
    registry = [
        RegistryEntry(1, "Northwind Trading Inc.", "northwind trading", "US"),
        RegistryEntry(2, "Acme Logistics Ltd", "acme logistics", "UK"),
        RegistryEntry(3, "Beacon Health Systems LLC", "beacon health systems", "US"),
        RegistryEntry(4, "Pinnacle Cloud Systems Inc.", "pinnacle cloud systems", "US"),
        RegistryEntry(5, "Pinnacle Cloud Holdings Ltd", "pinnacle cloud holdings", "UK"),
        RegistryEntry(6, "Zenith Orbital Dynamics Inc.", "zenith orbital dynamics", "US"),
    ]
    cfg = CleanReconcileSettings(
        env="ci",
        database_url=SecretStr("postgres://postgres:postgres@localhost:5432/unused"),
        llm_provider="openai",
        llm_model="gpt-4o-mini",
    )

    reconcile_rows(
        [row_with_pii_in_raw],
        registry,
        batch_id=uuid4(),
        run_id=uuid4(),
        settings=cfg,
    )

    assert len(captured_requests) == 1
    full_prompt_text = " ".join(m.content for m in captured_requests[0].messages)
    for pii_value in ("Jane Doe", "jane.doe@example.com", "+1-555-0199", "123 Secret St"):
        assert pii_value not in full_prompt_text

    payload = json.loads(captured_requests[0].messages[1].content)
    assert set(payload.keys()) == {"raw_company_name", "candidates"}
    assert payload["raw_company_name"] == "Pinnacle Cloud"
    assert len(payload["candidates"]) <= 5
    for cand in payload["candidates"]:
        assert set(cand.keys()) == {"company_id", "legal_name", "jurisdiction"}
