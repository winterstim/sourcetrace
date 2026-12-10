from datetime import date
from pathlib import Path

from clean_reconcile.schemas import get_schema
from clean_reconcile.stager import stage_file
from clean_reconcile.validator import (
    normalize_amount,
    normalize_currency,
    normalize_date,
    normalize_label,
    validate_staged_rows,
)

REPO_ROOT = Path(__file__).resolve().parents[3]
FIXTURES_DIR = REPO_ROOT / "fixtures" / "messy_ledger"


def test_normalize_label_cases() -> None:
    assert normalize_label("  Northwind Trading Inc. ") == ("Northwind Trading Inc.", None)
    assert normalize_label(None)[1][0] == "MISSING_REQUIRED_FIELD"  # type: ignore[index]
    assert normalize_label("   ")[1][0] == "MISSING_REQUIRED_FIELD"  # type: ignore[index]
    assert normalize_label(42)[1][0] == "SCHEMA_TYPE_ERROR"  # type: ignore[index]


def test_normalize_amount_handles_symbols_commas_parens_and_rejects_bad() -> None:
    assert normalize_amount("$1,234.50")[0] == 123450
    assert normalize_amount("£2,500.00")[0] == 250000
    assert normalize_amount("($150.00)")[0] == -15000
    assert normalize_amount("€1.234,50")[0] == 123450
    assert normalize_amount("150,25")[0] == 15025
    assert normalize_amount("€150,25")[0] == 15025
    assert normalize_amount("(150,25)")[0] == -15025
    assert normalize_amount(845.5)[0] == 84550
    assert normalize_amount(-42)[0] == -4200

    assert normalize_amount(None)[1][0] == "MISSING_REQUIRED_FIELD"  # type: ignore[index]
    assert normalize_amount("   ")[1][0] == "MISSING_REQUIRED_FIELD"  # type: ignore[index]
    assert normalize_amount("N/A")[1][0] == "INVALID_AMOUNT"  # type: ignore[index]
    assert normalize_amount("12.345")[1][0] == "INVALID_AMOUNT"  # type: ignore[index]
    assert normalize_amount("150,2555")[1][0] == "INVALID_AMOUNT"  # type: ignore[index]
    assert normalize_amount("1.234,567")[1][0] == "INVALID_AMOUNT"  # type: ignore[index]
    assert normalize_amount(True)[1][0] == "SCHEMA_TYPE_ERROR"  # type: ignore[index]
    assert normalize_amount([100])[1][0] == "SCHEMA_TYPE_ERROR"  # type: ignore[index]


def test_normalize_date_handles_iso_unambiguous_and_locale() -> None:
    assert normalize_date("2026-01-05")[0] == date(2026, 1, 5)
    assert normalize_date("2026/01/05")[0] == date(2026, 1, 5)
    assert normalize_date("25/01/2026", locale_hint="en_US")[0] == date(2026, 1, 25)
    assert normalize_date("01/25/2026", locale_hint="en_GB")[0] == date(2026, 1, 25)
    assert normalize_date("02 Feb 2026")[0] == date(2026, 2, 2)
    assert normalize_date("05/01/2026", locale_hint="en_GB")[0] == date(2026, 1, 5)
    assert normalize_date("05/01/2026", locale_hint="en_US")[0] == date(2026, 5, 1)

    assert normalize_date("2026-13-45")[1][0] == "INVALID_DATE"  # type: ignore[index]
    assert normalize_date("2026-02-30")[1][0] == "INVALID_DATE"  # type: ignore[index]
    assert normalize_date("")[1][0] == "MISSING_REQUIRED_FIELD"  # type: ignore[index]
    assert normalize_date(12345)[1][0] == "SCHEMA_TYPE_ERROR"  # type: ignore[index]


def test_normalize_currency_cases() -> None:
    assert normalize_currency(" usd ")[0] == "USD"
    assert normalize_currency(None)[1][0] == "MISSING_REQUIRED_FIELD"  # type: ignore[index]
    assert normalize_currency("   ")[1][0] == "MISSING_REQUIRED_FIELD"  # type: ignore[index]
    assert normalize_currency(840)[1][0] == "SCHEMA_TYPE_ERROR"  # type: ignore[index]


def test_validate_sample_csv_routes_every_reason_code() -> None:
    schema = get_schema("company_ledger")
    staging = stage_file(FIXTURES_DIR / "sample.csv", "csv")
    try:
        outcome = validate_staged_rows(staging.conn, schema=schema, locale_hint="en_GB")
    finally:
        staging.conn.close()

    assert outcome.source_rows == 12
    assert len(outcome.validated) == 7
    assert len(outcome.quarantined) == 5

    by_row = {item.source_row_num: item.reason_code for item in outcome.quarantined}
    assert by_row == {
        8: "INVALID_DATE",
        9: "INVALID_CURRENCY",
        10: "INVALID_AMOUNT",
        11: "MISSING_REQUIRED_FIELD",
        12: "PARSE_ERROR",
    }

    row5 = next(r for r in outcome.validated if r.source_row_num == 5)
    assert row5.amount_minor_units == -15000
    assert row5.txn_date == date(2026, 1, 25)


def test_validate_sample_json_routes_schema_type_and_parse_errors() -> None:
    schema = get_schema("company_ledger")
    staging = stage_file(FIXTURES_DIR / "sample.json", "json")
    try:
        outcome = validate_staged_rows(staging.conn, schema=schema, locale_hint="en_GB")
    finally:
        staging.conn.close()

    assert outcome.source_rows == 10
    assert len(outcome.validated) == 6
    assert len(outcome.quarantined) == 4

    by_row = {item.source_row_num: item.reason_code for item in outcome.quarantined}
    assert by_row == {
        7: "SCHEMA_TYPE_ERROR",
        8: "MISSING_REQUIRED_FIELD",
        9: "INVALID_DATE",
        10: "PARSE_ERROR",
    }
