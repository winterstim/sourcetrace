-- The verification guards (scale, period, value checks) are versioned. A run records the guard
-- version it verified under, so a guard change re-extracts documents that were marked
-- completed under older guards, and stale verified values can be told apart from fresh ones.
-- Rows written before this migration carry NULL, which counts as "older than every version".
ALTER TABLE extract.extraction_runs
    ADD COLUMN IF NOT EXISTS guard_version TEXT;

ALTER TABLE extract.verified_extractions
    ADD COLUMN IF NOT EXISTS guard_version TEXT;
