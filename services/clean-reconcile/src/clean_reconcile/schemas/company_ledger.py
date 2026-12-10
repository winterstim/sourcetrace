from datetime import UTC, datetime
from typing import Any
from uuid import UUID

import pandera.pandas as pa
import psycopg

from clean_reconcile.models import LoadedRecord, RegistryEntry
from clean_reconcile.schemas.base import (
    ColumnAliases,
    ReconciliationSchema,
    build_standard_validation_schema,
    normalize_registry_label,
)

_LEGAL_SUFFIXES: frozenset[str] = frozenset(
    {
        "ag",
        "bv",
        "co",
        "company",
        "corp",
        "corporation",
        "gmbh",
        "inc",
        "incorporated",
        "limited",
        "llc",
        "llp",
        "lp",
        "ltd",
        "nv",
        "plc",
        "pty",
        "sa",
        "sarl",
    }
)

_COMPANY_COLUMN_ALIASES = ColumnAliases(
    label=("company_name", "entity_name"),
    txn_date=("txn_date", "date"),
    amount=("amount",),
    currency=("currency",),
    source_pointer=("source_pointer",),
)

_TIE_BREAKER_SYSTEM_PROMPT = (
    "You are an entity reconciliation tie-breaker. Given raw_label and up to 5 "
    "registry candidates (entity_id, canonical_name, context), select the single matching "
    "entity_id or null if none match with confidence. Return ONLY a valid EntityMatchDecision."
)


def normalize_company_label(raw: str) -> str:
    """Normalize a company name by folding Unicode, punctuation, and legal suffixes."""
    return normalize_registry_label(raw, strip_suffixes=_LEGAL_SUFFIXES)


def build_company_validation_schema(iso_codes: frozenset[str]) -> pa.DataFrameSchema:
    """Build the Pandera validation schema for company ledger rows."""
    return build_standard_validation_schema(iso_codes)


def fetch_company_registry_entries(conn: psycopg.Connection[Any]) -> list[RegistryEntry]:
    """Load read-only reference companies from registry_sync.companies."""
    rows = conn.execute(
        """
        SELECT id, legal_name, COALESCE(normalized_name, ''), jurisdiction
        FROM registry_sync.companies
        ORDER BY id
        """
    ).fetchall()
    if not conn.autocommit:
        conn.commit()
    return [
        RegistryEntry(
            entity_id=int(row[0]),
            canonical_name=str(row[1]),
            normalized_name=str(row[2]),
            context=str(row[3]),
        )
        for row in rows
    ]


def write_company_loaded_records(
    conn: psycopg.Connection[Any],
    batch_id: UUID,
    run_id: UUID,
    records: list[LoadedRecord],
) -> None:
    """Insert reconciled records into clean_reconcile.loaded_records."""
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
            INSERT INTO clean_reconcile.loaded_records (
                record_id, batch_id, source_row_num, raw_company_name,
                matched_company_id, match_method, match_score,
                amount_minor_units, currency, txn_date, source_pointer, loaded_at
            ) VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s)
            """,
            params,
        )


COMPANY_LEDGER_SCHEMA = ReconciliationSchema(
    name="company_ledger",
    column_aliases=_COMPANY_COLUMN_ALIASES,
    strip_suffixes=_LEGAL_SUFFIXES,
    normalize_name=normalize_company_label,
    build_validation_schema=build_company_validation_schema,
    tie_breaker_system_prompt=_TIE_BREAKER_SYSTEM_PROMPT,
    fetch_registry_entries=fetch_company_registry_entries,
    write_loaded_records=write_company_loaded_records,
    loaded_table_name="clean_reconcile.loaded_records",
)
