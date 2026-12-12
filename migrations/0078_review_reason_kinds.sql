-- A rejection for the wrong column or row and a value that does not match its words are
-- different problems to a reader. The review summary now splits the pending VALUE_MISMATCH
-- items by what the guard said (from the start of the stored detail). Still counts only: the
-- detail text is used to choose a label and is never exposed.
CREATE OR REPLACE VIEW report.v_review_queue_summary AS
SELECT 'extract'::text AS source_service,
       CASE
           WHEN rq.reason_code <> 'VALUE_MISMATCH' THEN rq.reason_code
           WHEN rq.reason_detail LIKE 'Period mismatch:%' THEN 'PERIOD_MISMATCH'
           WHEN rq.reason_detail LIKE 'Segment mismatch:%' THEN 'SEGMENT_MISMATCH'
           WHEN rq.reason_detail LIKE 'Label mismatch:%' THEN 'LABEL_MISMATCH'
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
