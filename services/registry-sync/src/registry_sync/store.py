import json
from datetime import datetime
from typing import Any
from uuid import UUID

import psycopg

from registry_sync.models import (
    CompanyFactRecord,
    CompanyRecord,
    EntityWatermark,
    FetchResult,
    SourceName,
    SyncStatusValue,
    SyncTarget,
)


def insert_sync_status(
    conn: psycopg.Connection[Any],
    *,
    run_id: UUID,
    source: str,
    started_at: datetime,
    entities_requested: int,
    config_snapshot: dict[str, object],
) -> None:
    """Insert an initial 'running' record into registry_sync.sync_status."""
    with conn.transaction():
        conn.execute(
            """
            INSERT INTO registry_sync.sync_status (
                run_id, source, status, started_at, finished_at,
                entities_requested, entities_succeeded, entities_skipped_unchanged,
                entities_failed, facts_upserted, requests_made, rate_limit_429_count,
                error_summary, config_snapshot
            )
            VALUES (%s, %s, 'running', %s, NULL, %s, 0, 0, 0, 0, 0, 0, NULL, %s::jsonb)
            """,
            (
                run_id,
                source,
                started_at,
                entities_requested,
                json.dumps(config_snapshot),
            ),
        )


def finish_sync_status(
    conn: psycopg.Connection[Any],
    *,
    run_id: UUID,
    status: SyncStatusValue,
    finished_at: datetime,
    entities_succeeded: int,
    entities_skipped_unchanged: int,
    entities_failed: int,
    facts_upserted: int,
    requests_made: int,
    rate_limit_429_count: int,
    error_summary: str | None,
) -> None:
    """Finalize a registry_sync.sync_status record with final counts and status."""
    with conn.transaction():
        conn.execute(
            """
            UPDATE registry_sync.sync_status
            SET status = %s,
                finished_at = %s,
                entities_succeeded = %s,
                entities_skipped_unchanged = %s,
                entities_failed = %s,
                facts_upserted = %s,
                requests_made = %s,
                rate_limit_429_count = %s,
                error_summary = %s
            WHERE run_id = %s
            """,
            (
                status,
                finished_at,
                entities_succeeded,
                entities_skipped_unchanged,
                entities_failed,
                facts_upserted,
                requests_made,
                rate_limit_429_count,
                error_summary,
                run_id,
            ),
        )


def load_watermarks(
    conn: psycopg.Connection[Any],
    targets: list[SyncTarget],
) -> dict[tuple[SourceName, str], EntityWatermark]:
    """Load existing per-entity watermarks for the requested targets."""
    if not targets:
        return {}
    sources = [t.source for t in targets]
    entity_keys = [t.external_id for t in targets]
    with conn.transaction():
        rows = conn.execute(
            """
            SELECT w.source, w.entity_key, w.last_filed_date, w.last_etag, w.last_payload_hash
            FROM registry_sync.watermarks AS w
            JOIN UNNEST(%s::text[], %s::text[]) AS t(source, entity_key)
              ON w.source = t.source AND w.entity_key = t.entity_key
            """,
            (sources, entity_keys),
        ).fetchall()
    result: dict[tuple[SourceName, str], EntityWatermark] = {}
    for row in rows:
        src: SourceName = row[0]
        key = str(row[1])
        result[(src, key)] = EntityWatermark(
            source=src,
            entity_key=key,
            last_filed_date=row[2],
            last_etag=row[3],
            last_payload_hash=row[4].strip() if isinstance(row[4], str) else row[4],
        )
    return result


def _upsert_company(
    cur: psycopg.Cursor[Any],
    company: CompanyRecord,
    *,
    synced_at: datetime,
    run_id: UUID,
) -> int:
    row = cur.execute(
        """
        INSERT INTO registry_sync.companies (
            source, external_id, legal_name, normalized_name, jurisdiction,
            status, company_type, sic_codes, incorporation_date,
            registered_country, registered_locality, source_url, raw_hash,
            source_updated_at, synced_at, last_run_id
        )
        VALUES (
            %s, %s, %s, %s, %s,
            %s, %s, %s, %s,
            %s, %s, %s, %s,
            %s, %s, %s
        )
        ON CONFLICT (source, external_id) DO UPDATE SET
            legal_name = EXCLUDED.legal_name,
            normalized_name = EXCLUDED.normalized_name,
            jurisdiction = EXCLUDED.jurisdiction,
            status = EXCLUDED.status,
            company_type = EXCLUDED.company_type,
            sic_codes = EXCLUDED.sic_codes,
            incorporation_date = EXCLUDED.incorporation_date,
            registered_country = EXCLUDED.registered_country,
            registered_locality = EXCLUDED.registered_locality,
            source_url = EXCLUDED.source_url,
            raw_hash = EXCLUDED.raw_hash,
            source_updated_at = EXCLUDED.source_updated_at,
            synced_at = EXCLUDED.synced_at,
            last_run_id = EXCLUDED.last_run_id
        RETURNING id
        """,
        (
            company.source,
            company.external_id,
            company.legal_name,
            company.normalized_name,
            company.jurisdiction,
            company.status,
            company.company_type,
            company.sic_codes,
            company.incorporation_date,
            company.registered_country,
            company.registered_locality,
            company.source_url,
            company.raw_hash,
            company.source_updated_at,
            synced_at,
            run_id,
        ),
    ).fetchone()
    assert row is not None
    return int(row[0])


def _upsert_facts(
    cur: psycopg.Cursor[Any],
    company_id: int,
    facts: list[CompanyFactRecord],
    *,
    synced_at: datetime,
) -> int:
    if not facts:
        return 0
    params = [
        (
            company_id,
            fact.taxonomy,
            fact.concept,
            fact.unit,
            fact.val,
            fact.accn,
            fact.form,
            fact.filed_date,
            fact.period_start,
            fact.period_end,
            fact.fiscal_year,
            fact.fiscal_period,
            fact.source_url,
            synced_at,
        )
        for fact in facts
    ]
    cur.executemany(
        """
        INSERT INTO registry_sync.company_facts (
            company_id, taxonomy, concept, unit, val, accn, form,
            filed_date, period_start, period_end, fiscal_year,
            fiscal_period, source_url, synced_at
        )
        VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s)
        ON CONFLICT (company_id, taxonomy, concept, unit, accn, period_start, period_end, form)
        DO UPDATE SET
            val = EXCLUDED.val,
            filed_date = EXCLUDED.filed_date,
            fiscal_year = EXCLUDED.fiscal_year,
            fiscal_period = EXCLUDED.fiscal_period,
            source_url = EXCLUDED.source_url,
            synced_at = EXCLUDED.synced_at
        """,
        params,
    )
    return len(facts)


def _upsert_watermark(
    cur: psycopg.Cursor[Any],
    *,
    target: SyncTarget,
    result: FetchResult,
    synced_at: datetime,
    run_id: UUID,
) -> None:
    cur.execute(
        """
        INSERT INTO registry_sync.watermarks (
            source, entity_key, last_filed_date, last_etag,
            last_payload_hash, last_synced_at, last_run_id
        )
        VALUES (%s, %s, %s, %s, %s, %s, %s)
        ON CONFLICT (source, entity_key) DO UPDATE SET
            last_filed_date = COALESCE(
                EXCLUDED.last_filed_date, registry_sync.watermarks.last_filed_date
            ),
            last_etag = COALESCE(EXCLUDED.last_etag, registry_sync.watermarks.last_etag),
            last_payload_hash = COALESCE(
                EXCLUDED.last_payload_hash, registry_sync.watermarks.last_payload_hash
            ),
            last_synced_at = EXCLUDED.last_synced_at,
            last_run_id = EXCLUDED.last_run_id
        """,
        (
            target.source,
            target.external_id,
            result.last_filed_date,
            result.etag,
            result.payload_hash,
            synced_at,
            run_id,
        ),
    )


def persist_entity_sync(
    conn: psycopg.Connection[Any],
    *,
    run_id: UUID,
    target: SyncTarget,
    result: FetchResult,
    synced_at: datetime,
) -> int:
    """Commit one entity's company, facts, and watermark inside a single transaction."""
    with conn.transaction(), conn.cursor() as cur:
        facts_count = 0
        if result.status == "fetched":
            if result.company is None:
                raise ValueError("Fetched result must include company record")
            company_id = _upsert_company(
                cur,
                result.company,
                synced_at=synced_at,
                run_id=run_id,
            )
            facts_count = _upsert_facts(
                cur,
                company_id,
                result.facts,
                synced_at=synced_at,
            )
        _upsert_watermark(
            cur,
            target=target,
            result=result,
            synced_at=synced_at,
            run_id=run_id,
        )
        return facts_count
