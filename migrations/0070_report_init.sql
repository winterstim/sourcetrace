CREATE SCHEMA IF NOT EXISTS report;

CREATE TABLE IF NOT EXISTS report.publish_runs (
    run_id UUID PRIMARY KEY,
    publish_key TEXT NOT NULL UNIQUE,
    source_watermark TEXT NOT NULL DEFAULT '',
    git_sha TEXT,
    targets_status JSONB NOT NULL DEFAULT '{}'::jsonb,
    bundle_bytes BIGINT NOT NULL DEFAULT 0 CHECK (bundle_bytes >= 0),
    published_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
);

-- One row per verified value and citation. Left joins keep a value that has no
-- citation visible (NULL page_num / bbox_norm) so the publish gates can reject it.
CREATE OR REPLACE VIEW report.v_verified_facts AS
SELECT
    ve.extraction_id,
    ve.doc_id,
    ve.doc_type,
    ve.field_path,
    ve.value_raw,
    ve.value_normalized,
    ve.currency,
    c.citation_id,
    c.page_num,
    c.bbox_norm,
    c.match_method,
    c.match_score,
    d.source_uri,
    dp.image_path,
    ve.verified_at
FROM extract.verified_extractions AS ve
JOIN ingest_docs.documents AS d ON d.doc_id = ve.doc_id
LEFT JOIN extract.citations AS c ON c.extraction_id = ve.extraction_id
LEFT JOIN extract.document_pages AS dp
    ON dp.doc_id = c.doc_id AND dp.page_num = c.page_num;

-- Counts only. Never exposes proposed values or raw payloads.
CREATE OR REPLACE VIEW report.v_review_queue_summary AS
SELECT 'extract'::text AS source_service, rq.reason_code, COUNT(*)::bigint AS item_count
FROM extract.review_queue AS rq
WHERE rq.status = 'pending'
GROUP BY rq.reason_code
UNION ALL
SELECT 'clean_reconcile'::text AS source_service, qr.reason_code, COUNT(*)::bigint AS item_count
FROM clean_reconcile.quarantined_records AS qr
GROUP BY qr.reason_code;

CREATE OR REPLACE VIEW report.v_bench_comparison AS
SELECT
    br.run_id,
    br.golden_set_id,
    br.runner_name,
    br.client_version,
    br.model_id,
    br.billing_mode,
    br.status,
    br.started_at,
    COUNT(dr.result_id)::bigint AS docs_total,
    AVG(dr.accuracy_score)::double precision AS avg_accuracy,
    AVG(dr.verified_citation_rate)::double precision AS avg_verified_citation_rate,
    COALESCE(
        AVG(CASE WHEN dr.status = 'refused' THEN 1.0 ELSE 0.0 END)::double precision, 0.0
    ) AS refusal_rate,
    COALESCE(SUM(dr.cost_usd), 0)::double precision AS total_cost_usd,
    COALESCE(AVG(dr.latency_ms), 0)::double precision AS avg_latency_ms
FROM mcp_bench.bench_runs AS br
LEFT JOIN mcp_bench.doc_results AS dr ON dr.run_id = br.run_id
GROUP BY br.run_id;

-- loaded_actual / quarantined_actual are recounted from the record tables so the
-- conservation proof does not rely on the batch header alone.
CREATE OR REPLACE VIEW report.v_reconciliation_audit AS
SELECT
    b.batch_id,
    b.source_format,
    b.source_rows,
    b.loaded_rows,
    b.quarantined_rows,
    (SELECT COUNT(*) FROM clean_reconcile.loaded_records AS lr
        WHERE lr.batch_id = b.batch_id)::bigint AS loaded_actual,
    (SELECT COUNT(*) FROM clean_reconcile.quarantined_records AS qr
        WHERE qr.batch_id = b.batch_id)::bigint AS quarantined_actual,
    b.conservation_verified,
    b.status,
    b.finished_at,
    rs.status AS registry_sync_status,
    rs.finished_at AS registry_synced_at
FROM clean_reconcile.batches AS b
LEFT JOIN LATERAL (
    SELECT s.status, s.finished_at
    FROM registry_sync.sync_status AS s
    ORDER BY s.started_at DESC, s.run_id
    LIMIT 1
) AS rs ON TRUE;
