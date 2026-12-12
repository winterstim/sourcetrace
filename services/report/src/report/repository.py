from typing import Any, cast

import psycopg
from pydantic import JsonValue

from report.models import (
    BenchRow,
    Fact,
    ReconRow,
    ReportData,
    ReviewConflict,
    ReviewRow,
)

_FACTS_SQL = """
    SELECT f.extraction_id, f.doc_id, f.doc_type, f.field_path, f.value_raw, f.value_normalized,
           f.currency, f.citation_id, f.page_num, f.bbox_norm, f.match_method, f.match_score,
           f.image_path, f.verified_at, ve.provenance, ve.provenance_detail,
           d.mime_type, d.form_type, c.bbox_precision, ve.guard_version
    FROM report.v_verified_facts AS f
    JOIN extract.verified_extractions AS ve ON ve.extraction_id = f.extraction_id
    JOIN ingest_docs.documents AS d ON d.doc_id = f.doc_id
    LEFT JOIN extract.citations AS c ON c.citation_id = f.citation_id
    ORDER BY f.doc_id, f.field_path, f.page_num NULLS LAST, f.extraction_id,
             f.citation_id NULLS LAST
"""

_REVIEW_SQL = """
    SELECT source_service, reason_code, item_count
    FROM report.v_review_queue_summary
    ORDER BY source_service, reason_code
"""

_BENCH_SQL = """
    SELECT run_id, golden_set_id, runner_name, client_version, model_id, billing_mode, status,
           docs_total, avg_accuracy, avg_verified_citation_rate, refusal_rate,
           total_cost_usd, avg_latency_ms
    FROM report.v_bench_comparison
    WHERE status IN ('completed', 'partial')
    ORDER BY runner_name, model_id, client_version, started_at, run_id
"""

_RECON_SQL = """
    SELECT batch_id, source_format, source_rows, loaded_rows, quarantined_rows,
           loaded_actual, quarantined_actual, conservation_verified, status,
           registry_sync_status, registry_synced_at
    FROM report.v_reconciliation_audit
    ORDER BY finished_at NULLS LAST, batch_id
"""

_CONFLICT_SQL = """
    SELECT DISTINCT rq.doc_id, rq.field_path
    FROM extract.review_queue AS rq
    JOIN extract.verified_extractions AS ve
      ON ve.doc_id = rq.doc_id
     AND ve.schema_version = rq.schema_version
     AND ve.field_path = rq.field_path
    WHERE rq.status = 'pending'
    ORDER BY rq.doc_id, rq.field_path
"""


def _fact_from_row(row: tuple[Any, ...]) -> Fact:
    bbox = None if row[9] is None else tuple(round(float(v), 6) for v in row[9])
    return Fact(
        extraction_id=str(row[0]),
        doc_id=str(row[1]).strip(),
        doc_type=str(row[2]),
        field_path=str(row[3]),
        value_raw=str(row[4]),
        value_normalized=cast(JsonValue, row[5]),
        currency=None if row[6] is None else str(row[6]).strip(),
        citation_id=None if row[7] is None else str(row[7]),
        page_num=None if row[8] is None else int(row[8]),
        bbox_norm=bbox,
        match_method=None if row[10] is None else str(row[10]),
        match_score=None if row[11] is None else round(float(row[11]), 4),
        image_path=None if row[12] is None else str(row[12]),
        verified_at=row[13],
        provenance=str(row[14]),
        provenance_detail=None if row[15] is None else str(row[15]),
        mime_type=None if row[16] is None else str(row[16]),
        form_type=None if row[17] is None or not str(row[17]).strip() else str(row[17]).strip(),
        citation_precision=None if row[18] is None else str(row[18]),
        guard_version=None if row[19] is None else str(row[19]),
    )


def _bench_from_row(row: tuple[Any, ...]) -> BenchRow:
    return BenchRow(
        run_id=str(row[0]),
        golden_set_id=str(row[1]),
        runner_name=str(row[2]),
        client_version=str(row[3]),
        model_id=str(row[4]),
        billing_mode=str(row[5]),
        status=str(row[6]),
        docs_total=int(row[7]),
        avg_accuracy=None if row[8] is None else round(float(row[8]), 4),
        avg_verified_citation_rate=None if row[9] is None else round(float(row[9]), 4),
        refusal_rate=round(float(row[10]), 4),
        total_cost_usd=round(float(row[11]), 6),
        avg_latency_ms=round(float(row[12]), 1),
    )


def _recon_from_row(row: tuple[Any, ...]) -> ReconRow:
    return ReconRow(
        batch_id=str(row[0]),
        source_format=str(row[1]),
        source_rows=int(row[2]),
        loaded_rows=int(row[3]),
        quarantined_rows=int(row[4]),
        loaded_actual=int(row[5]),
        quarantined_actual=int(row[6]),
        conservation_verified=bool(row[7]),
        status=str(row[8]),
        registry_sync_status=None if row[9] is None else str(row[9]),
        registry_synced_at=None if row[10] is None else row[10].isoformat(),
    )


def load_report_data(conn: psycopg.Connection[Any]) -> ReportData:
    """Read every report view once, in deterministic order."""
    facts = [_fact_from_row(row) for row in conn.execute(_FACTS_SQL).fetchall()]
    reviews = [
        ReviewRow(str(row[0]), str(row[1]), int(row[2]))
        for row in conn.execute(_REVIEW_SQL).fetchall()
    ]
    bench = [_bench_from_row(row) for row in conn.execute(_BENCH_SQL).fetchall()]
    recon = [_recon_from_row(row) for row in conn.execute(_RECON_SQL).fetchall()]
    conflicts = [
        ReviewConflict(str(row[0]).strip(), str(row[1]))
        for row in conn.execute(_CONFLICT_SQL).fetchall()
    ]
    return ReportData(facts=facts, reviews=reviews, bench=bench, recon=recon, conflicts=conflicts)
