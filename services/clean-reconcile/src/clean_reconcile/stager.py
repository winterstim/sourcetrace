import csv
import hashlib
import json
from contextlib import ExitStack
from pathlib import Path

import charset_normalizer
import duckdb
import pandas as pd

from clean_reconcile.models import SourceFormat, StagedRow, StagingOutcome


class StagingError(ValueError):
    """Raised when an input file cannot be read, decoded, or framed into rows."""


class EmptyInputError(StagingError):
    """Raised when an input file contains zero data records."""


def decode_raw_bytes(raw_bytes: bytes) -> tuple[str, str]:
    """Decode raw file bytes using BOM, strict UTF-8, charset-normalizer, and cp1252 fallback."""
    if not raw_bytes or not raw_bytes.strip():
        raise EmptyInputError("Input file is empty")

    if raw_bytes.startswith(b"\xef\xbb\xbf"):
        try:
            text = raw_bytes.decode("utf-8-sig")
            if not text.strip():
                raise EmptyInputError("Input file contains only a BOM and whitespace")
            return text, "utf-8-sig"
        except UnicodeDecodeError as exc:
            raise StagingError(f"Failed to decode UTF-8 BOM input: {exc}") from exc

    if raw_bytes.startswith((b"\xff\xfe", b"\xfe\xff")):
        try:
            text = raw_bytes.decode("utf-16")
            if not text.strip():
                raise EmptyInputError("Input file contains only whitespace")
            return text, "utf-16"
        except UnicodeDecodeError as exc:
            raise StagingError(f"Failed to decode UTF-16 input: {exc}") from exc

    try:
        text = raw_bytes.decode("utf-8")
        if not text.strip():
            raise EmptyInputError("Input file contains only whitespace")
        return text, "utf-8"
    except UnicodeDecodeError:
        pass

    best = charset_normalizer.from_bytes(
        raw_bytes,
        cp_isolation=["cp1252", "iso8859_1", "utf_16"],
    ).best()
    if best is not None:
        encoding = best.encoding
        text = str(best)
        if not text.strip():
            raise EmptyInputError("Input file contains only whitespace")
        return text, encoding

    try:
        text = raw_bytes.decode("cp1252", errors="strict")
    except UnicodeDecodeError as exc:
        raise StagingError(f"Unable to decode input bytes as UTF-8 or cp1252: {exc}") from exc

    if not text.strip():
        raise EmptyInputError("Input file contains only whitespace")
    return text, "cp1252"


def _strip_trailing_blank_lines(lines: list[str]) -> list[str]:
    trimmed = list(lines)
    while trimmed and not trimmed[-1].strip():
        trimmed.pop()
    return trimmed


def _parse_csv_rows(text: str) -> list[StagedRow]:
    lines = _strip_trailing_blank_lines(text.splitlines())
    if not lines:
        raise EmptyInputError("CSV input has no header or data rows")

    header_line = lines[0]
    try:
        parsed_headers = list(csv.reader([header_line], strict=True))
    except csv.Error as exc:
        raise StagingError(f"Malformed CSV header row: {exc}") from exc

    if not parsed_headers or not parsed_headers[0]:
        raise StagingError("CSV header row is empty")

    headers = [col.strip() for col in parsed_headers[0]]
    if any(not col for col in headers):
        raise StagingError("CSV header contains an empty column name")
    if len(set(headers)) != len(headers):
        raise StagingError("CSV header contains duplicate column names")

    data_lines = lines[1:]
    if not data_lines:
        raise EmptyInputError("CSV input contains a header but zero data rows")

    staged: list[StagedRow] = []
    for row_num, raw_line in enumerate(data_lines, start=1):
        if not raw_line.strip():
            staged.append(
                StagedRow(
                    source_row_num=row_num,
                    raw_line=raw_line,
                    parsed_ok=False,
                    parse_error="Blank physical line in CSV data",
                    payload_json=None,
                )
            )
            continue

        try:
            parsed_records = list(csv.reader([raw_line], strict=True))
        except csv.Error as exc:
            staged.append(
                StagedRow(
                    source_row_num=row_num,
                    raw_line=raw_line,
                    parsed_ok=False,
                    parse_error=f"CSV parse error: {exc}",
                    payload_json=None,
                )
            )
            continue

        values = parsed_records[0] if parsed_records else []
        if len(values) != len(headers):
            staged.append(
                StagedRow(
                    source_row_num=row_num,
                    raw_line=raw_line,
                    parsed_ok=False,
                    parse_error=(
                        f"Ragged CSV row: expected {len(headers)} columns, got {len(values)}"
                    ),
                    payload_json=None,
                )
            )
            continue

        payload = dict(zip(headers, values, strict=True))
        staged.append(
            StagedRow(
                source_row_num=row_num,
                raw_line=raw_line,
                parsed_ok=True,
                parse_error=None,
                payload_json=json.dumps(payload, ensure_ascii=False),
            )
        )

    return staged


def _parse_jsonl_rows(text: str) -> list[StagedRow]:
    lines = _strip_trailing_blank_lines(text.splitlines())
    if not lines:
        raise EmptyInputError("JSONL input contains zero lines")

    staged: list[StagedRow] = []
    for row_num, raw_line in enumerate(lines, start=1):
        if not raw_line.strip():
            staged.append(
                StagedRow(
                    source_row_num=row_num,
                    raw_line=raw_line,
                    parsed_ok=False,
                    parse_error="Blank line in JSONL input",
                    payload_json=None,
                )
            )
            continue
        try:
            obj = json.loads(raw_line)
        except RecursionError:
            staged.append(
                StagedRow(
                    source_row_num=row_num,
                    raw_line=raw_line,
                    parsed_ok=False,
                    parse_error="JSONL parse error: nesting too deep",
                    payload_json=None,
                )
            )
            continue
        except json.JSONDecodeError as exc:
            staged.append(
                StagedRow(
                    source_row_num=row_num,
                    raw_line=raw_line,
                    parsed_ok=False,
                    parse_error=f"JSONL parse error: {exc.msg}",
                    payload_json=None,
                )
            )
            continue

        if not isinstance(obj, dict):
            staged.append(
                StagedRow(
                    source_row_num=row_num,
                    raw_line=raw_line,
                    parsed_ok=False,
                    parse_error=f"Expected JSON object per line, got {type(obj).__name__}",
                    payload_json=None,
                )
            )
            continue

        try:
            payload_json = json.dumps(obj, ensure_ascii=False)
        except RecursionError:
            staged.append(
                StagedRow(
                    source_row_num=row_num,
                    raw_line=raw_line,
                    parsed_ok=False,
                    parse_error="JSONL parse error: nesting too deep",
                    payload_json=None,
                )
            )
            continue
        staged.append(
            StagedRow(
                source_row_num=row_num,
                raw_line=raw_line,
                parsed_ok=True,
                parse_error=None,
                payload_json=payload_json,
            )
        )
    return staged


def _parse_json_rows(text: str, file_path: Path) -> list[StagedRow]:
    if file_path.suffix.lower() == ".jsonl":
        return _parse_jsonl_rows(text)

    stripped = text.lstrip()
    if stripped.startswith("["):
        try:
            parsed = json.loads(text)
        except json.JSONDecodeError as exc:
            raise StagingError(f"Malformed JSON array input: {exc.msg}") from exc
        except RecursionError as exc:
            raise StagingError("JSON array input is nested too deeply") from exc
        if not isinstance(parsed, list):
            raise StagingError(f"Expected JSON array, got {type(parsed).__name__}")
        if not parsed:
            raise EmptyInputError("JSON array contains zero records")

        staged: list[StagedRow] = []
        for row_num, element in enumerate(parsed, start=1):
            try:
                raw_line = json.dumps(element, ensure_ascii=False)
            except RecursionError:
                staged.append(
                    StagedRow(
                        source_row_num=row_num,
                        raw_line="",
                        parsed_ok=False,
                        parse_error="JSON element nesting too deep",
                        payload_json=None,
                    )
                )
                continue
            if not isinstance(element, dict):
                staged.append(
                    StagedRow(
                        source_row_num=row_num,
                        raw_line=raw_line,
                        parsed_ok=False,
                        parse_error=f"Expected JSON object element, got {type(element).__name__}",
                        payload_json=None,
                    )
                )
                continue
            staged.append(
                StagedRow(
                    source_row_num=row_num,
                    raw_line=raw_line,
                    parsed_ok=True,
                    parse_error=None,
                    payload_json=raw_line,
                )
            )
        return staged

    if stripped.startswith("{"):
        try:
            parsed_obj = json.loads(text)
        except json.JSONDecodeError:
            return _parse_jsonl_rows(text)
        if isinstance(parsed_obj, dict):
            raise StagingError(
                "Expected top-level JSON array or JSONL lines; nested object envelopes are rejected"
            )

    return _parse_jsonl_rows(text)


DEFAULT_MAX_INPUT_BYTES = 50 * 1024 * 1024


def stage_file(
    input_path: Path,
    source_format: SourceFormat,
    *,
    duckdb_path: Path | None = None,
    max_input_bytes: int = DEFAULT_MAX_INPUT_BYTES,
) -> StagingOutcome:
    """Read, decode, frame into 1-based physical rows, and stage into a DuckDB connection."""
    if not input_path.exists():
        raise FileNotFoundError(f"Input file not found: {input_path}")
    if not input_path.is_file():
        raise StagingError(f"Input path is not a regular file: {input_path}")

    try:
        file_size = input_path.stat().st_size
    except OSError as exc:
        raise StagingError(f"Unable to stat input file {input_path}: {exc}") from exc
    if file_size > max_input_bytes:
        raise StagingError(
            f"Input file {input_path} exceeds max_input_bytes ({file_size} > {max_input_bytes})"
        )

    try:
        raw_bytes = input_path.read_bytes()
    except OSError as exc:
        raise StagingError(f"Unable to read input file {input_path}: {exc}") from exc

    source_sha256 = hashlib.sha256(raw_bytes).hexdigest()
    text, detected_encoding = decode_raw_bytes(raw_bytes)

    if source_format == "csv":
        staged_rows = _parse_csv_rows(text)
    elif source_format == "json":
        staged_rows = _parse_json_rows(text, input_path)
    else:
        raise ValueError(f"Unsupported source_format: {source_format}")

    if duckdb_path is not None:
        duckdb_path.parent.mkdir(parents=True, exist_ok=True)
        conn = duckdb.connect(str(duckdb_path))
    else:
        conn = duckdb.connect(":memory:")

    # The connection is closed on any failure below and handed to the caller on success.
    with ExitStack() as cleanup:
        cleanup.callback(conn.close)
        conn.execute(
            """
            CREATE OR REPLACE TABLE raw_rows (
                source_row_num BIGINT,
                raw_line TEXT,
                parsed_ok BOOLEAN,
                parse_error TEXT,
                payload_json TEXT
            )
            """
        )

        frame = pd.DataFrame(
            [
                {
                    "source_row_num": row.source_row_num,
                    "raw_line": row.raw_line,
                    "parsed_ok": row.parsed_ok,
                    "parse_error": row.parse_error,
                    "payload_json": row.payload_json,
                }
                for row in staged_rows
            ]
        )
        conn.register("_staged_input", frame)
        try:
            conn.execute(
                """
                INSERT INTO raw_rows BY NAME
                SELECT source_row_num, raw_line, parsed_ok, parse_error, payload_json
                FROM _staged_input
                """
            )
        finally:
            conn.unregister("_staged_input")

        count_row = conn.execute("SELECT COUNT(*) FROM raw_rows").fetchone()
        staged_count = int(count_row[0]) if count_row is not None else 0
        if staged_count != len(staged_rows):
            raise StagingError(
                f"DuckDB staging count mismatch: expected {len(staged_rows)}, got {staged_count}"
            )
        cleanup.pop_all()

    return StagingOutcome(
        conn=conn,
        source_sha256=source_sha256,
        source_format=source_format,
        source_rows=staged_count,
        detected_encoding=detected_encoding,
    )
