CREATE SCHEMA IF NOT EXISTS clean_reconcile;

CREATE TABLE IF NOT EXISTS clean_reconcile.batches (
    batch_id UUID PRIMARY KEY,
    run_id UUID NOT NULL,
    source_uri TEXT NOT NULL,
    source_format TEXT NOT NULL CHECK (source_format IN ('csv', 'json')),
    source_sha256 CHAR(64) NOT NULL,
    schema_version TEXT NOT NULL,
    source_rows INT NOT NULL CHECK (source_rows >= 0),
    loaded_rows INT NOT NULL CHECK (loaded_rows >= 0),
    quarantined_rows INT NOT NULL CHECK (quarantined_rows >= 0),
    conservation_verified BOOLEAN NOT NULL DEFAULT FALSE,
    status TEXT NOT NULL CHECK (status IN ('running', 'completed', 'partial', 'failed')),
    started_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    finished_at TIMESTAMPTZ
);

CREATE TABLE IF NOT EXISTS clean_reconcile.loaded_records (
    record_id UUID PRIMARY KEY,
    batch_id UUID NOT NULL REFERENCES clean_reconcile.batches(batch_id) ON DELETE CASCADE,
    source_row_num INT NOT NULL CHECK (source_row_num >= 1),
    raw_company_name TEXT NOT NULL,
    matched_company_id BIGINT NOT NULL,
    match_method TEXT NOT NULL CHECK (match_method IN ('exact', 'rapidfuzz', 'llm')),
    match_score NUMERIC(5, 2),
    amount_minor_units BIGINT NOT NULL,
    currency CHAR(3) NOT NULL,
    txn_date DATE NOT NULL,
    source_pointer TEXT NOT NULL,
    loaded_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    UNIQUE (batch_id, source_row_num)
);

DO $$
BEGIN
    IF to_regclass('registry_sync.companies') IS NOT NULL
       AND NOT EXISTS (
           SELECT 1
           FROM pg_constraint
           WHERE conname = 'fk_clean_reconcile_loaded_matched_company'
       ) THEN
        ALTER TABLE clean_reconcile.loaded_records
            ADD CONSTRAINT fk_clean_reconcile_loaded_matched_company
            FOREIGN KEY (matched_company_id) REFERENCES registry_sync.companies(id);
    END IF;
END $$;

CREATE TABLE IF NOT EXISTS clean_reconcile.quarantined_records (
    quarantine_id UUID PRIMARY KEY,
    batch_id UUID NOT NULL REFERENCES clean_reconcile.batches(batch_id) ON DELETE CASCADE,
    source_row_num INT NOT NULL CHECK (source_row_num >= 1),
    reason_code TEXT NOT NULL,
    reason_detail TEXT NOT NULL,
    raw_payload JSONB NOT NULL,
    quarantined_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    UNIQUE (batch_id, source_row_num)
);

CREATE TABLE IF NOT EXISTS clean_reconcile.reconciliation_reports (
    batch_id UUID PRIMARY KEY REFERENCES clean_reconcile.batches(batch_id) ON DELETE CASCADE,
    proof_json JSONB NOT NULL,
    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
);

CREATE INDEX IF NOT EXISTS idx_clean_reconcile_loaded_batch
    ON clean_reconcile.loaded_records (batch_id);

CREATE INDEX IF NOT EXISTS idx_clean_reconcile_quarantined_reason
    ON clean_reconcile.quarantined_records (reason_code);
