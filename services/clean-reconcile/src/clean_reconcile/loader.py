import json
from datetime import UTC, datetime
from decimal import Decimal
from typing import Any
from uuid import NAMESPACE_URL, UUID, uuid5

import duckdb
import psycopg

from clean_reconcile.models import (
    BatchProof,
    LoadedRecord,
    MatchBreakdown,
    QuarantinedRow,
    SourceFormat,
)


class ConservationProofError(RuntimeError):
    """Raised when the 3-layer row conservation invariant fails."""


def compute_batch_id(source_sha256: str, schema_version: str) -> UUID:
    """Compute the deterministic UUIDv5 batch_id for an input file and schema version."""
    return uuid5(NAMESPACE_URL, f"{source_sha256}:{schema_version}")


def verify_duckdb_staging(duck_conn: duckdb.DuckDBPyConnection, source_rows: int) -> None:
    """Verify Layer 1 conservation in DuckDB: raw_rows covers 1..source_rows without gaps."""
    row = duck_conn.execute(
        """
        SELECT
            COUNT(*) AS total_cnt,
            COUNT(DISTINCT source_row_num) AS distinct_cnt,
            COALESCE(MIN(source_row_num), 0) AS min_row,
            COALESCE(MAX(source_row_num), 0) AS max_row
        FROM raw_rows
        """
    ).fetchone()
    if row is None:
        raise ConservationProofError("DuckDB raw_rows check returned no result")
    total_cnt, distinct_cnt, min_row, max_row = (int(row[0]), int(row[1]), int(row[2]), int(row[3]))
    if (
        source_rows <= 0
        or total_cnt != source_rows
        or distinct_cnt != source_rows
        or min_row != 1
        or max_row != source_rows
    ):
        raise ConservationProofError(
            f"Layer 1 DuckDB conservation failed: source_rows={source_rows}, "
            f"total={total_cnt}, distinct={distinct_cnt}, min={min_row}, max={max_row}"
        )


def verify_python_partition(
    source_rows: int,
    loaded: list[LoadedRecord],
    quarantined: list[QuarantinedRow],
) -> None:
    """Verify Layer 2 conservation in Python: loaded and quarantined form an exact partition."""
    loaded_nums = [item.source_row_num for item in loaded]
    quarantined_nums = [item.source_row_num for item in quarantined]
    loaded_set = set(loaded_nums)
    quarantined_set = set(quarantined_nums)

    if len(loaded_set) != len(loaded_nums):
        raise ConservationProofError("Duplicate source_row_num detected in loaded records")
    if len(quarantined_set) != len(quarantined_nums):
        raise ConservationProofError("Duplicate source_row_num detected in quarantined records")
    if not loaded_set.isdisjoint(quarantined_set):
        overlap = sorted(loaded_set & quarantined_set)
        raise ConservationProofError(f"Loaded and quarantined row numbers overlap: {overlap[:10]}")
    if len(loaded) + len(quarantined) != source_rows:
        raise ConservationProofError(
            f"Row conservation sum mismatch: source_rows={source_rows}, "
            f"loaded={len(loaded)}, quarantined={len(quarantined)}"
        )
    expected_set = set(range(1, source_rows + 1))
    actual_set = loaded_set | quarantined_set
    if actual_set != expected_set:
        missing = sorted(expected_set - actual_set)[:10]
        extra = sorted(actual_set - expected_set)[:10]
        raise ConservationProofError(
            f"Row coverage mismatch: missing={missing}, unexpected={extra}"
        )


def _verify_sql_conservation(
    conn: psycopg.Connection[Any],
    *,
    batch_id: UUID,
    source_rows: int,
    expected_loaded: int,
    expected_quarantined: int,
) -> None:
    row = conn.execute(
        """
        WITH all_nums AS (
            SELECT source_row_num FROM clean_reconcile.loaded_records WHERE batch_id = %s
            UNION ALL
            SELECT source_row_num FROM clean_reconcile.quarantined_records WHERE batch_id = %s
        )
        SELECT
            (SELECT COUNT(*) FROM clean_reconcile.loaded_records WHERE batch_id = %s)
                AS loaded_cnt,
            (SELECT COUNT(*) FROM clean_reconcile.quarantined_records WHERE batch_id = %s)
                AS quarantined_cnt,
            (SELECT COUNT(*) FROM all_nums) AS total_cnt,
            (SELECT COUNT(DISTINCT source_row_num) FROM all_nums) AS distinct_cnt,
            (SELECT COALESCE(MIN(source_row_num), 0) FROM all_nums) AS min_row,
            (SELECT COALESCE(MAX(source_row_num), 0) FROM all_nums) AS max_row
        """,
        (batch_id, batch_id, batch_id, batch_id),
    ).fetchone()
    if row is None:
        raise ConservationProofError("SQL conservation verification returned no result")

    loaded_cnt, quarantined_cnt, total_cnt, distinct_cnt, min_row, max_row = (
        int(row[0]),
        int(row[1]),
        int(row[2]),
        int(row[3]),
        int(row[4]),
        int(row[5]),
    )
    if (
        loaded_cnt != expected_loaded
        or quarantined_cnt != expected_quarantined
        or total_cnt != source_rows
        or distinct_cnt != source_rows
        or min_row != 1
        or max_row != source_rows
    ):
        raise ConservationProofError(
            f"Layer 3 SQL conservation failed for batch {batch_id}: "
            f"expected=({expected_loaded}, {expected_quarantined}, {source_rows}), "
            f"actual_loaded={loaded_cnt}, actual_quarantined={quarantined_cnt}, "
            f"total={total_cnt}, distinct={distinct_cnt}, min={min_row}, max={max_row}"
        )


def _insert_loaded_records(conn: psycopg.Connection[Any], loaded: list[LoadedRecord]) -> None:
    if not loaded:
        return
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
        for rec in loaded
    ]
    with conn.cursor() as cur:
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


def _insert_quarantined_records(
    conn: psycopg.Connection[Any],
    *,
    batch_id: UUID,
    quarantined: list[QuarantinedRow],
) -> None:
    if not quarantined:
        return
    now = datetime.now(UTC)
    params = [
        (
            uuid5(batch_id, str(item.source_row_num)),
            batch_id,
            item.source_row_num,
            item.reason_code,
            item.reason_detail,
            json.dumps(item.raw_payload, ensure_ascii=False),
            now,
        )
        for item in quarantined
    ]
    with conn.cursor() as cur:
        cur.executemany(
            """
            INSERT INTO clean_reconcile.quarantined_records (
                quarantine_id, batch_id, source_row_num, reason_code,
                reason_detail, raw_payload, quarantined_at
            ) VALUES (%s, %s, %s, %s, %s, %s::jsonb, %s)
            """,
            params,
        )


def _upsert_batch_header(
    conn: psycopg.Connection[Any],
    *,
    batch_id: UUID,
    run_id: UUID,
    source_uri: str,
    source_format: SourceFormat,
    source_sha256: str,
    schema_version: str,
    source_rows: int,
    loaded_rows: int,
    quarantined_rows: int,
    conservation_verified: bool,
    status: str,
    started_at: datetime,
    finished_at: datetime | None,
) -> None:
    conn.execute(
        """
        INSERT INTO clean_reconcile.batches (
            batch_id, run_id, source_uri, source_format, source_sha256,
            schema_version, source_rows, loaded_rows, quarantined_rows,
            conservation_verified, status, started_at, finished_at
        ) VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s)
        ON CONFLICT (batch_id) DO UPDATE SET
            run_id = EXCLUDED.run_id,
            source_uri = EXCLUDED.source_uri,
            source_format = EXCLUDED.source_format,
            source_sha256 = EXCLUDED.source_sha256,
            schema_version = EXCLUDED.schema_version,
            source_rows = EXCLUDED.source_rows,
            loaded_rows = EXCLUDED.loaded_rows,
            quarantined_rows = EXCLUDED.quarantined_rows,
            conservation_verified = EXCLUDED.conservation_verified,
            status = EXCLUDED.status,
            started_at = EXCLUDED.started_at,
            finished_at = EXCLUDED.finished_at
        """,
        (
            batch_id,
            run_id,
            source_uri,
            source_format,
            source_sha256,
            schema_version,
            source_rows,
            loaded_rows,
            quarantined_rows,
            conservation_verified,
            status,
            started_at,
            finished_at,
        ),
    )


def _ensure_idle_transaction(conn: psycopg.Connection[Any]) -> None:
    if not conn.autocommit and conn.info.transaction_status != psycopg.pq.TransactionStatus.IDLE:
        conn.commit()


def _record_failed_batch(
    conn: psycopg.Connection[Any],
    *,
    batch_id: UUID,
    run_id: UUID,
    source_uri: str,
    source_format: SourceFormat,
    source_sha256: str,
    schema_version: str,
    source_rows: int,
    started_at: datetime,
) -> None:
    _ensure_idle_transaction(conn)
    with conn.transaction():
        _upsert_batch_header(
            conn,
            batch_id=batch_id,
            run_id=run_id,
            source_uri=source_uri,
            source_format=source_format,
            source_sha256=source_sha256,
            schema_version=schema_version,
            source_rows=source_rows,
            loaded_rows=0,
            quarantined_rows=0,
            conservation_verified=False,
            status="failed",
            started_at=started_at,
            finished_at=datetime.now(UTC),
        )


def build_quarantine_summary(quarantined: list[QuarantinedRow]) -> dict[str, int]:
    """Count quarantined rows grouped by reason_code in sorted key order."""
    counts: dict[str, int] = {}
    for item in quarantined:
        counts[item.reason_code] = counts.get(item.reason_code, 0) + 1
    return dict(sorted(counts.items()))


def persist_reconciled_batch(
    conn: psycopg.Connection[Any],
    *,
    batch_id: UUID,
    run_id: UUID,
    source_uri: str,
    source_format: SourceFormat,
    source_sha256: str,
    schema_version: str,
    source_rows: int,
    loaded: list[LoadedRecord],
    quarantined: list[QuarantinedRow],
    match_breakdown: MatchBreakdown,
    llm_calls: int,
    llm_cost_usd: Decimal,
    started_at: datetime,
) -> BatchProof:
    """Persist a batch idempotently inside a transaction with 3-layer conservation proof."""
    _ensure_idle_transaction(conn)
    try:
        verify_python_partition(source_rows, loaded, quarantined)
    except ConservationProofError:
        _record_failed_batch(
            conn,
            batch_id=batch_id,
            run_id=run_id,
            source_uri=source_uri,
            source_format=source_format,
            source_sha256=source_sha256,
            schema_version=schema_version,
            source_rows=source_rows,
            started_at=started_at,
        )
        raise

    quarantine_by_reason = build_quarantine_summary(quarantined)
    proof = BatchProof(
        batch_id=batch_id,
        source_sha256=source_sha256,
        source_rows=source_rows,
        loaded_rows=len(loaded),
        quarantined_rows=len(quarantined),
        delta=0,
        verified=True,
        match_breakdown=match_breakdown,
        quarantine_by_reason=quarantine_by_reason,
        llm_calls=llm_calls,
        llm_cost_usd=llm_cost_usd,
    )

    try:
        with conn.transaction():
            _upsert_batch_header(
                conn,
                batch_id=batch_id,
                run_id=run_id,
                source_uri=source_uri,
                source_format=source_format,
                source_sha256=source_sha256,
                schema_version=schema_version,
                source_rows=source_rows,
                loaded_rows=0,
                quarantined_rows=0,
                conservation_verified=False,
                status="running",
                started_at=started_at,
                finished_at=None,
            )
            conn.execute(
                "DELETE FROM clean_reconcile.loaded_records WHERE batch_id = %s",
                (batch_id,),
            )
            conn.execute(
                "DELETE FROM clean_reconcile.quarantined_records WHERE batch_id = %s",
                (batch_id,),
            )
            conn.execute(
                "DELETE FROM clean_reconcile.reconciliation_reports WHERE batch_id = %s",
                (batch_id,),
            )

            _insert_loaded_records(conn, loaded)
            _insert_quarantined_records(conn, batch_id=batch_id, quarantined=quarantined)

            _verify_sql_conservation(
                conn,
                batch_id=batch_id,
                source_rows=source_rows,
                expected_loaded=len(loaded),
                expected_quarantined=len(quarantined),
            )

            finished_at = datetime.now(UTC)
            conn.execute(
                """
                INSERT INTO clean_reconcile.reconciliation_reports
                    (batch_id, proof_json, created_at)
                VALUES (%s, %s::jsonb, %s)
                """,
                (batch_id, json.dumps(proof.model_dump(mode="json")), finished_at),
            )
            conn.execute(
                """
                UPDATE clean_reconcile.batches
                SET loaded_rows = %s,
                    quarantined_rows = %s,
                    conservation_verified = TRUE,
                    status = 'completed',
                    finished_at = %s
                WHERE batch_id = %s
                """,
                (len(loaded), len(quarantined), finished_at, batch_id),
            )
    except (ConservationProofError, psycopg.Error):
        _record_failed_batch(
            conn,
            batch_id=batch_id,
            run_id=run_id,
            source_uri=source_uri,
            source_format=source_format,
            source_sha256=source_sha256,
            schema_version=schema_version,
            source_rows=source_rows,
            started_at=started_at,
        )
        raise

    return proof
