import json
from decimal import Decimal
from pathlib import Path

import psycopg
import pytest

from clean_reconcile.__main__ import main
from clean_reconcile.config import CleanReconcileSettings
from clean_reconcile.models import CleanReconcileResult, EntityMatchDecision
from clean_reconcile.runner import run_reconcile
from llm_adapter import LLMAdapterSettings, LLMRequest, LLMResponse, TokenUsage
from sourcetrace_platform.db import get_connection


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
        provider_request_id="req_bad_values",
        usage=TokenUsage(
            input_tokens=1,
            output_tokens=1,
            cached_input_tokens=0,
            total_tokens=2,
            estimated_cost_usd=Decimal("0.000001"),
            pricing_version="2026-12-09",
        ),
        latency_ms=1,
        attempts=1,
        prompt_sha256="c" * 64,
    )


GOOD_LINE = json.dumps(
    {
        "company_name": "Apple Inc.",
        "txn_date": "2026-01-05",
        "amount": "100.00",
        "currency": "USD",
        "source_pointer": "ledger:good",
    }
)


def _bad_line(amount: str, name: str = "Apple Inc.") -> str:
    # Hand-built so NaN/Infinity tokens reach the parser exactly as a ledger export writes them.
    return (
        '{"company_name": '
        + json.dumps(name)
        + ', "txn_date": "2026-01-05", "amount": '
        + amount
        + ', "currency": "USD", "source_pointer": "ledger:bad"}'
    )


def _run_jsonl(
    env: CleanReconcileSettings, tmp_path: Path, lines: list[str]
) -> CleanReconcileResult:
    path = tmp_path / "ledger.jsonl"
    path.write_text("\n".join(lines), encoding="utf-8")
    return run_reconcile(path, "json", settings=env)


@pytest.mark.parametrize("token", ["NaN", "Infinity", "-Infinity"])
def test_non_finite_amount_is_quarantined_not_fatal(
    clean_reconcile_env: CleanReconcileSettings,
    seeded_companies: list[tuple[int, str, str]],
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    token: str,
) -> None:
    assert len(seeded_companies) == 10
    monkeypatch.setattr("clean_reconcile.matcher.call_structured", _fake_llm_tiebreaker)
    result = _run_jsonl(clean_reconcile_env, tmp_path, [GOOD_LINE, _bad_line(token)])
    assert result.source_rows == 2
    assert result.loaded_rows == 1
    assert result.quarantined_rows == 1
    assert result.conservation_verified is True
    assert result.quarantine_by_reason == {"PARSE_ERROR": 1}

    with get_connection("clean_reconcile", settings=clean_reconcile_env) as conn:
        row = conn.execute(
            "SELECT source_row_num, reason_code FROM clean_reconcile.quarantined_records "
            "WHERE batch_id = %s",
            (result.batch_id,),
        ).fetchone()
    assert row == (2, "PARSE_ERROR")


def test_nul_in_string_field_is_quarantined(
    clean_reconcile_env: CleanReconcileSettings,
    seeded_companies: list[tuple[int, str, str]],
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    assert len(seeded_companies) == 10
    monkeypatch.setattr("clean_reconcile.matcher.call_structured", _fake_llm_tiebreaker)
    bad = json.dumps(
        {
            "company_name": "Apple\x00 Inc.",
            "txn_date": "2026-01-05",
            "amount": "5.00",
            "currency": "USD",
            "source_pointer": "ledger:nul",
        }
    )
    assert "\\u0000" in bad
    result = _run_jsonl(clean_reconcile_env, tmp_path, [bad, GOOD_LINE])
    assert result.loaded_rows == 1
    assert result.quarantined_rows == 1
    assert result.conservation_verified is True
    assert result.quarantine_by_reason == {"PARSE_ERROR": 1}


def test_nul_in_csv_line_is_quarantined(
    clean_reconcile_env: CleanReconcileSettings,
    seeded_companies: list[tuple[int, str, str]],
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    assert len(seeded_companies) == 10
    monkeypatch.setattr("clean_reconcile.matcher.call_structured", _fake_llm_tiebreaker)
    path = tmp_path / "ledger.csv"
    path.write_text(
        "company_name,txn_date,amount,currency,source_pointer\n"
        "Apple Inc.,2026-01-05,100.00,USD,ledger:ok\n"
        "Apple\x00 Inc.,2026-01-05,100.00,USD,ledger:nul\n",
        encoding="utf-8",
    )
    result = run_reconcile(path, "csv", settings=clean_reconcile_env)
    assert result.loaded_rows == 1
    assert result.quarantined_rows == 1
    assert result.conservation_verified is True
    assert result.quarantine_by_reason == {"PARSE_ERROR": 1}


def test_deeply_nested_jsonl_row_is_quarantined(
    clean_reconcile_env: CleanReconcileSettings,
    seeded_companies: list[tuple[int, str, str]],
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    assert len(seeded_companies) == 10
    monkeypatch.setattr("clean_reconcile.matcher.call_structured", _fake_llm_tiebreaker)
    depth = 200_000
    nested = '{"company_name": "Apple Inc.", "extra": ' + "[" * depth + "]" * depth + "}"
    result = _run_jsonl(clean_reconcile_env, tmp_path, [GOOD_LINE, nested])
    assert result.loaded_rows == 1
    assert result.quarantined_rows == 1
    assert result.conservation_verified is True
    assert result.quarantine_by_reason == {"PARSE_ERROR": 1}


def test_cli_deeply_nested_json_array_fails_cleanly(
    clean_reconcile_env: CleanReconcileSettings,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    assert clean_reconcile_env is not None
    depth = 200_000
    path = tmp_path / "deep.json"
    path.write_text("[" * depth + "]" * depth, encoding="utf-8")
    rc = main(["run", "--input", str(path), "--format", "json"])
    assert rc == 1
    err = capsys.readouterr().err
    assert "Traceback" not in err
    assert json.loads(err)["status"] == "failed"


def test_cli_database_error_exits_cleanly_without_dsn(
    clean_reconcile_env: CleanReconcileSettings,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    secret_dsn = clean_reconcile_env.database_url.get_secret_value()

    def _boom(*args: object, **kwargs: object) -> object:
        raise psycopg.OperationalError(f"connection failed for {secret_dsn}")

    monkeypatch.setattr("clean_reconcile.__main__.run_reconcile", _boom)
    rc = main(["run", "--input", "unused.csv", "--format", "csv"])
    assert rc == 1
    captured = capsys.readouterr()
    assert "Traceback" not in captured.err
    assert secret_dsn not in captured.err
    assert secret_dsn not in captured.out
    payload = json.loads(captured.err)
    assert payload["status"] == "failed"
    assert payload["error_type"] == "OperationalError"


def test_cli_recursion_error_exits_cleanly(
    clean_reconcile_env: CleanReconcileSettings,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    assert clean_reconcile_env is not None

    def _boom(*args: object, **kwargs: object) -> object:
        raise RecursionError("maximum recursion depth exceeded")

    monkeypatch.setattr("clean_reconcile.__main__.run_reconcile", _boom)
    rc = main(["run", "--input", "unused.csv", "--format", "csv"])
    assert rc == 1
    captured = capsys.readouterr()
    assert "Traceback" not in captured.err
    assert json.loads(captured.err)["error_type"] == "RecursionError"
