CREATE SCHEMA IF NOT EXISTS ingest_docs;

CREATE TABLE IF NOT EXISTS ingest_docs.ingest_runs (
    run_id UUID PRIMARY KEY,
    doc_source TEXT NOT NULL CHECK (doc_source IN ('edgar', 'synthetic_invoice', 'all')),
    config_hash TEXT NOT NULL,
    seed INTEGER,
    status TEXT NOT NULL CHECK (status IN ('running', 'completed', 'partial', 'failed')),
    started_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    finished_at TIMESTAMPTZ,
    docs_attempted INT NOT NULL DEFAULT 0,
    docs_ingested INT NOT NULL DEFAULT 0,
    docs_skipped_duplicate INT NOT NULL DEFAULT 0,
    docs_failed INT NOT NULL DEFAULT 0,
    error_summary JSONB
);

CREATE TABLE IF NOT EXISTS ingest_docs.documents (
    doc_id CHAR(64) PRIMARY KEY,
    doc_type TEXT NOT NULL CHECK (doc_type IN ('sec_filing', 'synthetic_invoice')),
    mime_type TEXT NOT NULL CHECK (mime_type IN ('text/html', 'application/pdf')),
    file_path TEXT NOT NULL,
    byte_size BIGINT NOT NULL CHECK (byte_size > 0),
    page_count INT,
    source_uri TEXT NOT NULL,
    locale_hint TEXT NOT NULL DEFAULT 'en_US',
    cik TEXT,
    accession_number TEXT,
    form_type TEXT,
    filing_date DATE,
    template_id TEXT,
    synthetic_seed INT,
    degradation_profile JSONB,
    ground_truth_path TEXT,
    first_seen_run_id UUID NOT NULL REFERENCES ingest_docs.ingest_runs(run_id),
    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
);

CREATE UNIQUE INDEX IF NOT EXISTS idx_ingest_docs_documents_edgar_unique
    ON ingest_docs.documents (doc_type, accession_number, source_uri)
    WHERE accession_number IS NOT NULL;

CREATE TABLE IF NOT EXISTS ingest_docs.run_documents (
    run_id UUID NOT NULL REFERENCES ingest_docs.ingest_runs(run_id),
    doc_id CHAR(64) NOT NULL REFERENCES ingest_docs.documents(doc_id),
    outcome TEXT NOT NULL CHECK (outcome IN ('inserted', 'deduplicated', 'failed')),
    PRIMARY KEY (run_id, doc_id)
);
