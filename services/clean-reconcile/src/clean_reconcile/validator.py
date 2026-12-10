import json
import math
import re
from dataclasses import dataclass
from datetime import date, datetime
from decimal import Decimal, InvalidOperation

import duckdb
import pandas as pd
import pandera.pandas as pa

from clean_reconcile.models import (
    QuarantinedRow,
    ReasonCode,
    ValidatedRow,
    ValidationOutcome,
)

_PG_BIGINT_MIN = -(2**63)
_PG_BIGINT_MAX = 2**63 - 1

_CURRENCY_SYMBOLS = frozenset({"$", "£", "€", "¥"})
_US_NUM_RE = re.compile(r"^(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?$")
_EU_NUM_RE = re.compile(r"^\d{1,3}(?:\.\d{3})+,\d{1,2}$")
_DMY_MDY_RE = re.compile(r"^(\d{1,2})[/-](\d{1,2})[/-](\d{4})$")
_ISO_SLASH_RE = re.compile(r"^(\d{4})/(\d{1,2})/(\d{1,2})$")

_NAMED_DATE_FORMATS = (
    "%d %b %Y",
    "%d %B %Y",
    "%b %d, %Y",
    "%B %d, %Y",
    "%b %d %Y",
    "%B %d %Y",
    "%d-%b-%Y",
    "%Y-%b-%d",
)

ISO_4217_CODES: frozenset[str] = frozenset(
    {
        "AED",
        "AFN",
        "ALL",
        "AMD",
        "ANG",
        "AOA",
        "ARS",
        "AUD",
        "AWG",
        "AZN",
        "BAM",
        "BBD",
        "BDT",
        "BGN",
        "BHD",
        "BIF",
        "BMD",
        "BND",
        "BOB",
        "BRL",
        "BSD",
        "BTN",
        "BWP",
        "BYN",
        "BZD",
        "CAD",
        "CDF",
        "CHF",
        "CLP",
        "CNY",
        "COP",
        "CRC",
        "CUP",
        "CVE",
        "CZK",
        "DJF",
        "DKK",
        "DOP",
        "DZD",
        "EGP",
        "ERN",
        "ETB",
        "EUR",
        "FJD",
        "FKP",
        "GBP",
        "GEL",
        "GHS",
        "GIP",
        "GMD",
        "GNF",
        "GTQ",
        "GYD",
        "HKD",
        "HNL",
        "HTG",
        "HUF",
        "IDR",
        "ILS",
        "INR",
        "IQD",
        "IRR",
        "ISK",
        "JMD",
        "JOD",
        "JPY",
        "KES",
        "KGS",
        "KHR",
        "KMF",
        "KPW",
        "KRW",
        "KWD",
        "KYD",
        "KZT",
        "LAK",
        "LBP",
        "LKR",
        "LRD",
        "LSL",
        "LYD",
        "MAD",
        "MDL",
        "MGA",
        "MKD",
        "MMK",
        "MNT",
        "MOP",
        "MRU",
        "MUR",
        "MVR",
        "MWK",
        "MXN",
        "MYR",
        "MZN",
        "NAD",
        "NGN",
        "NIO",
        "NOK",
        "NPR",
        "NZD",
        "OMR",
        "PAB",
        "PEN",
        "PGK",
        "PHP",
        "PKR",
        "PLN",
        "PYG",
        "QAR",
        "RON",
        "RSD",
        "RUB",
        "RWF",
        "SAR",
        "SBD",
        "SCR",
        "SDG",
        "SEK",
        "SGD",
        "SHP",
        "SLE",
        "SOS",
        "SRD",
        "SSP",
        "STN",
        "SYP",
        "SZL",
        "THB",
        "TJS",
        "TMT",
        "TND",
        "TOP",
        "TRY",
        "TTD",
        "TWD",
        "TZS",
        "UAH",
        "UGX",
        "USD",
        "UYU",
        "UZS",
        "VES",
        "VND",
        "VUV",
        "WST",
        "XAF",
        "XCD",
        "XOF",
        "XPF",
        "YER",
        "ZAR",
        "ZMW",
        "ZWL",
    }
)

_COMPANY_KEYS = ("company_name", "entity_name")
_DATE_KEYS = ("txn_date", "date")
_AMOUNT_KEYS = ("amount",)
_CURRENCY_KEYS = ("currency",)
_POINTER_KEYS = ("source_pointer",)

_REASON_PRIORITY: dict[ReasonCode, int] = {
    "SCHEMA_TYPE_ERROR": 0,
    "MISSING_REQUIRED_FIELD": 1,
    "INVALID_DATE": 2,
    "INVALID_CURRENCY": 3,
    "INVALID_AMOUNT": 4,
    "PARSE_ERROR": 5,
    "NO_REGISTRY_MATCH": 6,
    "AMBIGUOUS_MATCH_UNRESOLVED": 7,
}

_VALIDATION_SCHEMA = pa.DataFrameSchema(
    columns={
        "source_row_num": pa.Column(int, checks=[pa.Check.ge(1)], nullable=False),
        "raw_company_name": pa.Column(
            str,
            checks=[pa.Check.str_length(min_value=1)],
            nullable=False,
        ),
        "currency": pa.Column(
            str,
            checks=[
                pa.Check.str_matches(r"^[A-Z]{3}\Z"),
                pa.Check.isin(sorted(ISO_4217_CODES)),
            ],
            nullable=False,
        ),
        "amount_minor_units": pa.Column("Int64", nullable=False),
        "txn_date": pa.Column(pa.DateTime, nullable=False),
        "source_pointer": pa.Column(
            str,
            checks=[pa.Check.str_length(min_value=1)],
            nullable=False,
        ),
    },
    strict=False,
)


def _is_dayfirst_locale(locale_hint: str) -> bool:
    lowered = locale_hint.strip().lower().replace("-", "_")
    return not lowered.startswith("en_us")


def _lookup_field(payload: dict[str, object], keys: tuple[str, ...]) -> tuple[bool, object]:
    for key in keys:
        if key in payload:
            return True, payload[key]
    return False, None


def _is_missing_scalar(value: object) -> bool:
    if value is None:
        return True
    if isinstance(value, float) and math.isnan(value):
        return True
    return isinstance(value, str) and not value.strip()


def normalize_company_name(raw: object) -> tuple[str | None, tuple[ReasonCode, str] | None]:
    """Validate and trim a raw entity name without coercing non-string types."""
    if _is_missing_scalar(raw):
        return None, ("MISSING_REQUIRED_FIELD", "Missing required entity name")
    if not isinstance(raw, str):
        return None, (
            "SCHEMA_TYPE_ERROR",
            f"Entity name must be a string, got {type(raw).__name__}",
        )
    return raw.strip(), None


def normalize_amount(raw: object) -> tuple[int | None, tuple[ReasonCode, str] | None]:
    """Normalize formatted numeric or currency strings into integer minor units."""
    if isinstance(raw, (bool, list, dict)):
        return None, ("SCHEMA_TYPE_ERROR", f"Amount cannot be {type(raw).__name__}")
    if _is_missing_scalar(raw):
        return None, ("MISSING_REQUIRED_FIELD", "Missing required amount")

    dec: Decimal
    if isinstance(raw, int):
        dec = Decimal(raw)
    elif isinstance(raw, float):
        if not math.isfinite(raw):
            return None, ("INVALID_AMOUNT", f"Non-finite amount: {raw!r}")
        dec = Decimal(str(raw))
    elif isinstance(raw, str):
        parsed = _parse_amount_string(raw)
        if parsed is None:
            return None, ("INVALID_AMOUNT", f"Invalid amount format: {raw!r}")
        dec = parsed
    else:
        return None, ("SCHEMA_TYPE_ERROR", f"Amount cannot be {type(raw).__name__}")

    if not dec.is_finite():
        return None, ("INVALID_AMOUNT", f"Non-finite amount: {raw!r}")

    scaled = dec * 100
    if scaled % 1 != 0:
        return None, ("INVALID_AMOUNT", f"Amount exceeds 2 decimal places: {raw!r}")

    minor_units = int(scaled)
    if minor_units < _PG_BIGINT_MIN or minor_units > _PG_BIGINT_MAX:
        return None, ("INVALID_AMOUNT", f"Amount out of 64-bit integer range: {raw!r}")
    return minor_units, None


def _parse_amount_string(raw: str) -> Decimal | None:
    text = raw.strip()
    if not text:
        return None

    negative = False
    if text.startswith("(") and text.endswith(")"):
        negative = True
        text = text[1:-1].strip()
    elif "(" in text or ")" in text:
        return None

    while text and text[0] in _CURRENCY_SYMBOLS:
        text = text[1:].strip()
    while text and text[-1] in _CURRENCY_SYMBOLS:
        text = text[:-1].strip()

    if text.startswith("-"):
        if negative:
            return None
        negative = True
        text = text[1:].strip()
    elif text.startswith("+"):
        if negative:
            return None
        text = text[1:].strip()

    while text and text[0] in _CURRENCY_SYMBOLS:
        text = text[1:].strip()

    if not text:
        return None

    if _US_NUM_RE.fullmatch(text):
        normalized = text.replace(",", "")
    elif _EU_NUM_RE.fullmatch(text):
        normalized = text.replace(".", "").replace(",", ".")
    else:
        return None

    try:
        dec = Decimal(normalized)
    except InvalidOperation:
        return None
    return -dec if negative else dec


def normalize_date(
    raw: object,
    *,
    locale_hint: str = "en_GB",
) -> tuple[date | None, tuple[ReasonCode, str] | None]:
    """Parse strict ISO, unambiguous, or locale-guided date strings into a date."""
    if isinstance(raw, (bool, list, dict, int, float)) and not (
        isinstance(raw, float) and math.isnan(raw)
    ):
        return None, ("SCHEMA_TYPE_ERROR", f"Date must be a string, got {type(raw).__name__}")
    if _is_missing_scalar(raw):
        return None, ("MISSING_REQUIRED_FIELD", "Missing required txn_date")
    if not isinstance(raw, str):
        return None, ("SCHEMA_TYPE_ERROR", f"Date must be a string, got {type(raw).__name__}")

    text = raw.strip()
    if len(text) == 10 and text[4] == "-" and text[7] == "-":
        try:
            return date.fromisoformat(text), None
        except ValueError:
            return None, ("INVALID_DATE", f"Invalid ISO date: {raw!r}")

    slash_iso = _ISO_SLASH_RE.fullmatch(text)
    if slash_iso:
        try:
            return date(int(slash_iso[1]), int(slash_iso[2]), int(slash_iso[3])), None
        except ValueError:
            return None, ("INVALID_DATE", f"Invalid YYYY/MM/DD date: {raw!r}")

    if "T" in text:
        try:
            return datetime.fromisoformat(text.replace("Z", "+00:00")).date(), None
        except ValueError:
            return None, ("INVALID_DATE", f"Invalid ISO datetime: {raw!r}")

    for fmt in _NAMED_DATE_FORMATS:
        try:
            return datetime.strptime(text, fmt).date(), None
        except ValueError:
            continue

    match = _DMY_MDY_RE.fullmatch(text)
    if match:
        first = int(match[1])
        second = int(match[2])
        year = int(match[3])
        dayfirst = _is_dayfirst_locale(locale_hint)
        if first > 12 and 1 <= second <= 12:
            day, month = first, second
        elif second > 12 and 1 <= first <= 12:
            month, day = first, second
        elif dayfirst:
            day, month = first, second
        else:
            month, day = first, second
        try:
            return date(year, month, day), None
        except ValueError:
            return None, ("INVALID_DATE", f"Invalid calendar date: {raw!r}")

    return None, ("INVALID_DATE", f"Unrecognized date format: {raw!r}")


def normalize_currency(raw: object) -> tuple[str | None, tuple[ReasonCode, str] | None]:
    """Validate and uppercase a currency field for downstream Pandera checking."""
    if _is_missing_scalar(raw):
        return None, ("MISSING_REQUIRED_FIELD", "Missing required currency")
    if not isinstance(raw, str):
        return None, ("SCHEMA_TYPE_ERROR", f"Currency must be a string, got {type(raw).__name__}")
    return raw.strip().upper(), None


def _normalize_pointer(
    raw: object, source_row_num: int
) -> tuple[str | None, tuple[ReasonCode, str] | None]:
    if _is_missing_scalar(raw):
        return f"row:{source_row_num}", None
    if not isinstance(raw, str):
        return None, (
            "SCHEMA_TYPE_ERROR",
            f"source_pointer must be a string, got {type(raw).__name__}",
        )
    return raw.strip(), None


def _column_fallback_reason(column: str, check_name: str) -> ReasonCode:
    if check_name in {"not_nullable", "str_length(1, None)"}:
        return "MISSING_REQUIRED_FIELD"
    if check_name.startswith("dtype"):
        return "SCHEMA_TYPE_ERROR"
    if column == "currency":
        return "INVALID_CURRENCY"
    if column == "amount_minor_units":
        return "INVALID_AMOUNT"
    if column == "txn_date":
        return "INVALID_DATE"
    if column in {"raw_company_name", "source_pointer"}:
        return "MISSING_REQUIRED_FIELD"
    return "SCHEMA_TYPE_ERROR"


@dataclass(slots=True)
class _ParsedRow:
    source_row_num: int
    raw_company_name: str | None
    currency: str | None
    amount_minor_units: int | None
    txn_date: object
    source_pointer: str | None


def validate_staged_rows(
    duck_conn: duckdb.DuckDBPyConnection,
    *,
    locale_hint: str = "en_GB",
) -> ValidationOutcome:
    """Pull staged rows from DuckDB, normalize fields, and validate via lazy Pandera schema."""
    staged_df = duck_conn.execute(
        """
        SELECT source_row_num, raw_line, parsed_ok, parse_error, payload_json
        FROM raw_rows
        ORDER BY source_row_num
        """
    ).fetchdf()

    source_rows = len(staged_df)
    quarantined: list[QuarantinedRow] = []

    parsed_records: list[_ParsedRow] = []
    pre_errors: dict[tuple[int, str], tuple[ReasonCode, str]] = {}
    parsed_dates: dict[int, date] = {}
    raw_payloads: dict[int, dict[str, object]] = {}

    for row in staged_df.itertuples(index=False):
        row_num = int(row.source_row_num)
        raw_line = "" if pd.isna(row.raw_line) else str(row.raw_line)
        if not bool(row.parsed_ok):
            parse_err = "Row parse failed" if pd.isna(row.parse_error) else str(row.parse_error)
            quarantined.append(
                QuarantinedRow(
                    source_row_num=row_num,
                    reason_code="PARSE_ERROR",
                    reason_detail=parse_err,
                    raw_payload={"raw_line": raw_line},
                )
            )
            continue

        if pd.isna(row.payload_json):
            quarantined.append(
                QuarantinedRow(
                    source_row_num=row_num,
                    reason_code="PARSE_ERROR",
                    reason_detail="Staged row missing payload_json",
                    raw_payload={"raw_line": raw_line},
                )
            )
            continue

        payload_raw = json.loads(str(row.payload_json))
        if not isinstance(payload_raw, dict):
            quarantined.append(
                QuarantinedRow(
                    source_row_num=row_num,
                    reason_code="SCHEMA_TYPE_ERROR",
                    reason_detail=(
                        f"Row payload must be a JSON object, got {type(payload_raw).__name__}"
                    ),
                    raw_payload={"raw_line": raw_line},
                )
            )
            continue

        payload: dict[str, object] = {str(k): v for k, v in payload_raw.items()}
        raw_payloads[row_num] = payload
        df_idx = len(parsed_records)

        _, raw_company = _lookup_field(payload, _COMPANY_KEYS)
        _, raw_date = _lookup_field(payload, _DATE_KEYS)
        _, raw_amount = _lookup_field(payload, _AMOUNT_KEYS)
        _, raw_currency = _lookup_field(payload, _CURRENCY_KEYS)
        _, raw_pointer = _lookup_field(payload, _POINTER_KEYS)

        company_val, company_err = normalize_company_name(raw_company)
        if company_err is not None:
            pre_errors[(df_idx, "raw_company_name")] = company_err

        currency_val, currency_err = normalize_currency(raw_currency)
        if currency_err is not None:
            pre_errors[(df_idx, "currency")] = currency_err

        amount_val, amount_err = normalize_amount(raw_amount)
        if amount_err is not None:
            pre_errors[(df_idx, "amount_minor_units")] = amount_err

        date_val, date_err = normalize_date(raw_date, locale_hint=locale_hint)
        if date_err is not None:
            pre_errors[(df_idx, "txn_date")] = date_err
        elif date_val is not None:
            parsed_dates[row_num] = date_val

        pointer_val, pointer_err = _normalize_pointer(raw_pointer, row_num)
        if pointer_err is not None:
            pre_errors[(df_idx, "source_pointer")] = pointer_err

        parsed_records.append(
            _ParsedRow(
                source_row_num=row_num,
                raw_company_name=company_val,
                currency=currency_val,
                amount_minor_units=amount_val,
                txn_date=pd.Timestamp(date_val) if date_val is not None else pd.NaT,
                source_pointer=pointer_val,
            )
        )

    if not parsed_records:
        quarantined.sort(key=lambda item: item.source_row_num)
        return ValidationOutcome(validated=[], quarantined=quarantined, source_rows=source_rows)

    validation_df = pd.DataFrame(
        {
            "source_row_num": pd.Series(
                [r.source_row_num for r in parsed_records],
                dtype="int64",
            ),
            "raw_company_name": pd.Series(
                [r.raw_company_name for r in parsed_records],
                dtype="str",
            ),
            "currency": pd.Series(
                [r.currency for r in parsed_records],
                dtype="str",
            ),
            "amount_minor_units": pd.Series(
                [
                    r.amount_minor_units if r.amount_minor_units is not None else pd.NA
                    for r in parsed_records
                ],
                dtype="Int64",
            ),
            "txn_date": pd.to_datetime([r.txn_date for r in parsed_records]),
            "source_pointer": pd.Series(
                [r.source_pointer for r in parsed_records],
                dtype="str",
            ),
        }
    )

    row_failures: dict[int, list[tuple[ReasonCode, str]]] = {}
    try:
        _VALIDATION_SCHEMA.validate(validation_df, lazy=True)
    except pa.errors.SchemaErrors as err:
        for failure in err.failure_cases.itertuples(index=False):
            raw_idx = failure.index
            if raw_idx is None or pd.isna(raw_idx):
                continue
            df_idx = int(raw_idx)
            column = str(failure.column)
            check_name = str(failure.check)
            pre = pre_errors.get((df_idx, column))
            if pre is not None:
                reason_code, detail = pre
            else:
                reason_code = _column_fallback_reason(column, check_name)
                detail = f"Column {column!r} failed {check_name}: {failure.failure_case!r}"
            row_failures.setdefault(df_idx, []).append((reason_code, detail))

    for (df_idx, _column), pre_err in pre_errors.items():
        if pre_err not in row_failures.get(df_idx, []):
            row_failures.setdefault(df_idx, []).append(pre_err)

    validated: list[ValidatedRow] = []
    for df_idx, rec in enumerate(parsed_records):
        row_num = rec.source_row_num
        failures = row_failures.get(df_idx)
        if failures:
            failures_sorted = sorted(failures, key=lambda item: _REASON_PRIORITY[item[0]])
            primary_reason = failures_sorted[0][0]
            combined_detail = "; ".join(dict.fromkeys(detail for _, detail in failures_sorted))
            quarantined.append(
                QuarantinedRow(
                    source_row_num=row_num,
                    reason_code=primary_reason,
                    reason_detail=combined_detail,
                    raw_payload=raw_payloads[row_num],
                )
            )
            continue

        assert rec.amount_minor_units is not None
        validated.append(
            ValidatedRow(
                source_row_num=row_num,
                raw_company_name=str(rec.raw_company_name),
                amount_minor_units=rec.amount_minor_units,
                currency=str(rec.currency),
                txn_date=parsed_dates[row_num],
                source_pointer=str(rec.source_pointer),
                raw_payload=raw_payloads[row_num],
            )
        )

    quarantined.sort(key=lambda item: item.source_row_num)
    return ValidationOutcome(validated=validated, quarantined=quarantined, source_rows=source_rows)
