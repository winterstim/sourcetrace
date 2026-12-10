import csv
import io
import json
from decimal import Decimal
from pathlib import Path
from uuid import NAMESPACE_URL, uuid4, uuid5

from hypothesis import given, settings
from hypothesis import strategies as st
from pydantic import SecretStr

from clean_reconcile.config import CleanReconcileSettings
from clean_reconcile.loader import (
    compute_batch_id,
    verify_duckdb_staging,
    verify_python_partition,
)
from clean_reconcile.matcher import reconcile_rows
from clean_reconcile.models import RegistryEntry
from clean_reconcile.schemas import get_schema
from clean_reconcile.stager import stage_file
from clean_reconcile.validator import normalize_amount, validate_staged_rows


def _row_strategy() -> st.SearchStrategy[dict[str, str]]:
    companies = st.sampled_from(
        [
            "Northwind Trading Inc.",
            "Acme Logistics Ltd",
            "Unknown Corp XYZ",
            "",
            "   ",
        ]
    )
    dates = st.sampled_from(
        [
            "2026-01-05",
            "25/01/2026",
            "02 Feb 2026",
            "2026-13-45",
            "not-a-date",
            "",
        ]
    )
    amounts = st.sampled_from(
        [
            "$1,234.50",
            "(250.00)",
            "150,25",
            "100",
            "N/A",
            "12.345",
            "",
        ]
    )
    currencies = st.sampled_from(["USD", "GBP", "EUR", "BAD_CUR", "12", ""])
    return st.fixed_dictionaries(
        {
            "company_name": companies,
            "txn_date": dates,
            "amount": amounts,
            "currency": currencies,
        }
    )


@given(
    minor_units=st.integers(min_value=-10_000_000_00, max_value=10_000_000_00),
    symbol=st.sampled_from(["", "$", "£", "€"]),
    use_parens=st.booleans(),
)
@settings(max_examples=80)
def test_property_amount_normalization_roundtrip(
    minor_units: int,
    symbol: str,
    use_parens: bool,
) -> None:
    major = Decimal(minor_units) / Decimal(100)
    abs_major = abs(major)
    formatted_num = f"{abs_major:,.2f}"
    if minor_units < 0:
        text = f"({symbol}{formatted_num})" if use_parens else f"-{symbol}{formatted_num}"
    else:
        text = f"{symbol}{formatted_num}"

    parsed, err = normalize_amount(text)
    assert err is None
    assert parsed == minor_units


@given(
    rows=st.lists(_row_strategy(), min_size=1, max_size=25),
    corrupt_indices=st.lists(st.integers(min_value=0, max_value=24), max_size=5, unique=True),
)
@settings(max_examples=40, deadline=None)
def test_property_csv_conservation_under_randomized_corruption(
    tmp_path_factory: object,
    rows: list[dict[str, str]],
    corrupt_indices: list[int],
) -> None:
    tmp_dir: Path = tmp_path_factory.mktemp("prop_csv")  # type: ignore[attr-defined]
    csv_path = tmp_dir / "messy.csv"
    schema = get_schema("company_ledger")

    buf = io.StringIO()
    writer = csv.writer(buf, lineterminator="\n")
    writer.writerow(["company_name", "txn_date", "amount", "currency"])
    for idx, row in enumerate(rows):
        if idx in corrupt_indices:
            if idx % 2 == 0:
                buf.write("ragged_only_two_cols,2026-01-05\n")
            else:
                buf.write('"unclosed_quote,2026-01-05,$10.00,USD\n')
        else:
            writer.writerow([row["company_name"], row["txn_date"], row["amount"], row["currency"]])
    csv_path.write_text(buf.getvalue(), encoding="utf-8")

    staging = stage_file(csv_path, "csv")
    try:
        verify_duckdb_staging(staging.conn, staging.source_rows)
        validation = validate_staged_rows(staging.conn, schema=schema)
    finally:
        staging.conn.close()

    registry = [
        RegistryEntry(1, "Northwind Trading Inc.", "northwind trading", "US"),
        RegistryEntry(2, "Acme Logistics Ltd", "acme logistics", "UK"),
    ]
    cfg = CleanReconcileSettings(
        env="ci",
        database_url=SecretStr("postgres://postgres:postgres@localhost:5432/unused"),
    )
    match_outcome = reconcile_rows(
        validation.validated,
        registry,
        schema=schema,
        batch_id=uuid4(),
        run_id=uuid4(),
        settings=cfg,
    )
    all_quarantined = [*validation.quarantined, *match_outcome.quarantined]
    verify_python_partition(len(rows), match_outcome.loaded, all_quarantined)


@given(
    rows=st.lists(_row_strategy(), min_size=1, max_size=20),
    corrupt_indices=st.lists(st.integers(min_value=0, max_value=19), max_size=5, unique=True),
)
@settings(max_examples=40, deadline=None)
def test_property_jsonl_conservation_under_randomized_corruption(
    tmp_path_factory: object,
    rows: list[dict[str, str]],
    corrupt_indices: list[int],
) -> None:
    tmp_dir: Path = tmp_path_factory.mktemp("prop_jsonl")  # type: ignore[attr-defined]
    jsonl_path = tmp_dir / "messy.jsonl"
    schema = get_schema("company_ledger")

    lines: list[str] = []
    for idx, row in enumerate(rows):
        if idx in corrupt_indices:
            lines.append("{corrupt_json" if idx % 2 == 0 else '"not_an_object"')
        else:
            lines.append(json.dumps(row))
    jsonl_path.write_text("\n".join(lines), encoding="utf-8")

    staging = stage_file(jsonl_path, "json")
    try:
        verify_duckdb_staging(staging.conn, staging.source_rows)
        validation = validate_staged_rows(staging.conn, schema=schema)
    finally:
        staging.conn.close()

    registry = [
        RegistryEntry(1, "Northwind Trading Inc.", "northwind trading", "US"),
        RegistryEntry(2, "Acme Logistics Ltd", "acme logistics", "UK"),
    ]
    cfg = CleanReconcileSettings(
        env="ci",
        database_url=SecretStr("postgres://postgres:postgres@localhost:5432/unused"),
    )
    match_outcome = reconcile_rows(
        validation.validated,
        registry,
        schema=schema,
        batch_id=uuid4(),
        run_id=uuid4(),
        settings=cfg,
    )
    all_quarantined = [*validation.quarantined, *match_outcome.quarantined]
    verify_python_partition(len(rows), match_outcome.loaded, all_quarantined)


@given(
    sha_a=st.text(alphabet="0123456789abcdef", min_size=64, max_size=64),
    sha_b=st.text(alphabet="0123456789abcdef", min_size=64, max_size=64),
    schema_version=st.text(min_size=1, max_size=16),
    row_a=st.integers(min_value=1, max_value=100_000),
    row_b=st.integers(min_value=1, max_value=100_000),
)
@settings(max_examples=80)
def test_property_deterministic_uuidv5_ids(
    sha_a: str,
    sha_b: str,
    schema_version: str,
    row_a: int,
    row_b: int,
) -> None:
    batch_a1 = compute_batch_id(sha_a, schema_version)
    batch_a2 = compute_batch_id(sha_a, schema_version)
    batch_b = compute_batch_id(sha_b, schema_version)

    assert batch_a1 == batch_a2
    assert batch_a1.version == 5
    assert batch_a1 == uuid5(NAMESPACE_URL, f"{sha_a}:{schema_version}")
    if sha_a != sha_b:
        assert batch_a1 != batch_b

    rec_a1 = uuid5(batch_a1, str(row_a))
    rec_a2 = uuid5(batch_a1, str(row_a))
    rec_b = uuid5(batch_a1, str(row_b))
    assert rec_a1 == rec_a2
    assert rec_a1.version == 5
    if row_a != row_b:
        assert rec_a1 != rec_b
