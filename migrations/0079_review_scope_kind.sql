-- A sentence that limits an amount to part of the whole ("Scope mismatch: ...") is its own kind
-- of rejection in the review summary, next to the period, segment and label kinds. Still
-- counts only: the detail text is used to choose a label and is never exposed.
CREATE OR REPLACE VIEW report.v_review_queue_summary AS
SELECT 'extract'::text AS source_service,
       CASE
           WHEN rq.reason_code <> 'VALUE_MISMATCH' THEN rq.reason_code
           WHEN rq.reason_detail LIKE 'Period mismatch:%' THEN 'PERIOD_MISMATCH'
           WHEN rq.reason_detail LIKE 'Segment mismatch:%' THEN 'SEGMENT_MISMATCH'
           WHEN rq.reason_detail LIKE 'Label mismatch:%' THEN 'LABEL_MISMATCH'
           WHEN rq.reason_detail LIKE 'Scope mismatch:%' THEN 'SCOPE_MISMATCH'
           ELSE rq.reason_code
       END AS reason_code,
       COUNT(*)::bigint AS item_count
FROM extract.review_queue AS rq
WHERE rq.status = 'pending'
GROUP BY 2
UNION ALL
SELECT 'clean_reconcile'::text AS source_service, qr.reason_code, COUNT(*)::bigint AS item_count
FROM clean_reconcile.quarantined_records AS qr
GROUP BY qr.reason_code;
