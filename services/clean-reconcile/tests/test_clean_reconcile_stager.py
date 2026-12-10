import json
from pathlib import Path

import pytest

from clean_reconcile.stager import EmptyInputError, StagingError, stage_file

REPO_ROOT = Path(__file__).resolve().parents[3]
FIXTURES_DIR = REPO_ROOT / "fixtures" / "messy_ledger"


def test_stage_utf8_bom_csv_preserves_all_rows() -> None:
    staging = stage_file(FIXTURES_DIR / "sample.csv", "csv")
    try:
        assert staging.detected_encoding == "utf-8-sig"
        assert staging.source_rows == 12
        rows = staging.conn.execute(
            "SELECT source_row_num, parsed_ok, parse_error FROM raw_rows ORDER BY source_row_num"
        ).fetchall()
        assert [int(r[0]) for r in rows] == list(range(1, 13))
        assert rows[-1][1] is False
        assert "Ragged CSV row" in str(rows[-1][2])
    finally:
        staging.conn.close()


def test_stage_cp1252_csv_and_unclosed_quote(tmp_path: Path) -> None:
    csv_path = tmp_path / "cp1252.csv"
    content = (
        "company_name,txn_date,amount,currency\n"
        "\u201cCaf\xe9 Trading\u201d,2026-01-05,\u20ac120.00,EUR\n"
        '"Unclosed Quote Co,2026-01-06,$50.00,USD\n'
    )
    csv_path.write_bytes(content.encode("cp1252"))

    staging = stage_file(csv_path, "csv")
    try:
        assert staging.source_rows == 2
        rows = staging.conn.execute(
            "SELECT source_row_num, parsed_ok, payload_json, parse_error "
            "FROM raw_rows ORDER BY source_row_num"
        ).fetchall()
        assert rows[0][1] is True
        payload = json.loads(str(rows[0][2]))
        assert "Café Trading" in payload["company_name"]
        assert "€120.00" in payload["amount"]
        assert rows[1][1] is False
        assert "CSV parse error" in str(rows[1][3])
    finally:
        staging.conn.close()


def test_stage_json_array_and_non_object_element() -> None:
    staging = stage_file(FIXTURES_DIR / "sample.json", "json")
    try:
        assert staging.source_rows == 10
        rows = staging.conn.execute(
            "SELECT source_row_num, parsed_ok, parse_error FROM raw_rows ORDER BY source_row_num"
        ).fetchall()
        assert [int(r[0]) for r in rows] == list(range(1, 11))
        assert all(bool(r[1]) for r in rows[:9])
        assert rows[9][1] is False
        assert "Expected JSON object element" in str(rows[9][2])
    finally:
        staging.conn.close()


def test_stage_jsonl_captures_malformed_lines(tmp_path: Path) -> None:
    jsonl_path = tmp_path / "rows.jsonl"
    jsonl_path.write_text(
        "\n".join(
            [
                (
                    '{"company_name": "Northwind Trading Inc.", '
                    '"txn_date": "2026-01-05", "amount": "10.00", "currency": "USD"}'
                ),
                "{not valid json",
                "12345",
            ]
        ),
        encoding="utf-8",
    )
    staging = stage_file(jsonl_path, "json")
    try:
        assert staging.source_rows == 3
        rows = staging.conn.execute(
            "SELECT source_row_num, parsed_ok, parse_error FROM raw_rows ORDER BY source_row_num"
        ).fetchall()
        assert rows[0][1] is True
        assert rows[1][1] is False
        assert "JSONL parse error" in str(rows[1][2])
        assert rows[2][1] is False
        assert "Expected JSON object per line" in str(rows[2][2])
    finally:
        staging.conn.close()


def test_stage_rejects_empty_and_nested_envelope_and_missing(tmp_path: Path) -> None:
    empty_file = tmp_path / "empty.csv"
    empty_file.write_bytes(b"")
    with pytest.raises(EmptyInputError):
        stage_file(empty_file, "csv")

    header_only = tmp_path / "header_only.csv"
    header_only.write_text("company_name,txn_date,amount,currency\n", encoding="utf-8")
    with pytest.raises(EmptyInputError):
        stage_file(header_only, "csv")

    empty_json = tmp_path / "empty.json"
    empty_json.write_text("[]", encoding="utf-8")
    with pytest.raises(EmptyInputError):
        stage_file(empty_json, "json")

    nested_json = tmp_path / "nested.json"
    nested_json.write_text('{"records": []}', encoding="utf-8")
    with pytest.raises(StagingError, match="nested object envelopes"):
        stage_file(nested_json, "json")

    with pytest.raises(FileNotFoundError):
        stage_file(tmp_path / "missing.csv", "csv")


def test_stage_persists_to_file_duckdb(tmp_path: Path) -> None:
    db_file = tmp_path / "staging" / "stage.duckdb"
    staging = stage_file(FIXTURES_DIR / "sample.csv", "csv", duckdb_path=db_file)
    staging.conn.close()
    assert db_file.exists()


def test_stage_latin1_csv_and_ragged_extra_columns(tmp_path: Path) -> None:
    csv_path = tmp_path / "latin1.csv"
    content = (
        "company_name,txn_date,amount,currency\n"
        "M\xfcller & S\xf6hne GmbH,2026-01-05,\xa3500.00,GBP\n"
        "Acme Logistics Ltd,2026-01-06,$100.00,USD,EXTRA_COL\n"
    )
    csv_path.write_bytes(content.encode("latin-1"))

    staging = stage_file(csv_path, "csv")
    try:
        assert staging.source_rows == 2
        rows = staging.conn.execute(
            "SELECT source_row_num, parsed_ok, payload_json, parse_error "
            "FROM raw_rows ORDER BY source_row_num"
        ).fetchall()
        assert rows[0][1] is True
        payload = json.loads(str(rows[0][2]))
        assert "Müller" in payload["company_name"]
        assert "£500.00" in payload["amount"]
        assert rows[1][1] is False
        assert "Ragged CSV row" in str(rows[1][3])
    finally:
        staging.conn.close()


def test_stage_rejects_unreadable_directory_and_corrupt_json_array(tmp_path: Path) -> None:
    dir_path = tmp_path / "a_directory"
    dir_path.mkdir()
    with pytest.raises(StagingError, match="not a regular file"):
        stage_file(dir_path, "csv")

    corrupt_array = tmp_path / "corrupt.json"
    corrupt_array.write_text('[{"company_name": "Northwind"', encoding="utf-8")
    with pytest.raises(StagingError):
        stage_file(corrupt_array, "json")


def test_stage_rejects_oversized_input_before_reading(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    oversized = tmp_path / "oversized.csv"
    oversized.write_text(
        "company_name,txn_date,amount,currency\nNorthwind,2026-01-05,10.00,USD\n",
        encoding="utf-8",
    )

    def _forbid_read_bytes(_self: Path) -> bytes:
        raise AssertionError("read_bytes should not be called for oversized files")

    monkeypatch.setattr(Path, "read_bytes", _forbid_read_bytes)

    with pytest.raises(StagingError, match="exceeds max_input_bytes"):
        stage_file(oversized, "csv", max_input_bytes=16)
