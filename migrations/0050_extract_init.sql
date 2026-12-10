CREATE SCHEMA IF NOT EXISTS extract;

CREATE TABLE IF NOT EXISTS extract.extraction_runs (
    doc_run_id UUID PRIMARY KEY,
    run_id UUID NOT NULL,
    doc_id CHAR(64) NOT NULL REFERENCES ingest_docs.documents(doc_id),
    extractor_id TEXT NOT NULL,
    schema_version TEXT NOT NULL,
    status TEXT NOT NULL CHECK (status IN ('running', 'completed', 'partial', 'failed')),
    total_fields INT NOT NULL DEFAULT 0 CHECK (total_fields >= 0),
    verified_fields INT NOT NULL DEFAULT 0 CHECK (verified_fields >= 0),
    review_fields INT NOT NULL DEFAULT 0 CHECK (review_fields >= 0),
    refused_fields INT NOT NULL DEFAULT 0 CHECK (refused_fields >= 0),
    ocr_pages INT NOT NULL DEFAULT 0 CHECK (ocr_pages >= 0),
    token_input INT NOT NULL DEFAULT 0 CHECK (token_input >= 0),
    token_output INT NOT NULL DEFAULT 0 CHECK (token_output >= 0),
    cost_usd NUMERIC(10, 6) NOT NULL DEFAULT 0,
    duration_ms INT NOT NULL DEFAULT 0 CHECK (duration_ms >= 0),
    started_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    finished_at TIMESTAMPTZ,
    UNIQUE (run_id, doc_id)
);

CREATE TABLE IF NOT EXISTS extract.document_pages (
    doc_id CHAR(64) NOT NULL REFERENCES ingest_docs.documents(doc_id),
    page_num INT NOT NULL CHECK (page_num >= 1),
    width_pt REAL NOT NULL CHECK (width_pt > 0),
    height_pt REAL NOT NULL CHECK (height_pt > 0),
    rotation_applied INT NOT NULL CHECK (rotation_applied IN (0, 90, 180, 270)),
    ocr_used BOOLEAN NOT NULL,
    ocr_confidence REAL,
    page_text_preview TEXT NOT NULL DEFAULT '',
    tokens_sha256 CHAR(64) NOT NULL,
    image_path TEXT NOT NULL,
    PRIMARY KEY (doc_id, page_num)
);

CREATE TABLE IF NOT EXISTS extract.verified_extractions (
    extraction_id UUID PRIMARY KEY,
    doc_run_id UUID NOT NULL REFERENCES extract.extraction_runs(doc_run_id) ON DELETE CASCADE,
    doc_id CHAR(64) NOT NULL REFERENCES ingest_docs.documents(doc_id),
    doc_type TEXT NOT NULL,
    schema_version TEXT NOT NULL,
    field_path TEXT NOT NULL,
    value_raw TEXT NOT NULL,
    value_normalized JSONB NOT NULL,
    value_type TEXT NOT NULL CHECK (value_type IN ('number', 'currency', 'date', 'string')),
    currency CHAR(3),
    verified_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    UNIQUE (doc_id, schema_version, field_path)
);

CREATE TABLE IF NOT EXISTS extract.citations (
    citation_id UUID PRIMARY KEY,
    extraction_id UUID NOT NULL REFERENCES extract.verified_extractions(extraction_id) ON DELETE CASCADE,
    doc_id CHAR(64) NOT NULL REFERENCES ingest_docs.documents(doc_id),
    page_num INT NOT NULL CHECK (page_num >= 1),
    bbox_norm REAL[4] NOT NULL CHECK (
        array_length(bbox_norm, 1) = 4
        AND bbox_norm[1] >= 0.0 AND bbox_norm[1] < bbox_norm[3] AND bbox_norm[3] <= 1.0
        AND bbox_norm[2] >= 0.0 AND bbox_norm[2] < bbox_norm[4] AND bbox_norm[4] <= 1.0
    ),
    token_ids TEXT[] NOT NULL DEFAULT '{}',
    source_quote TEXT NOT NULL,
    match_method TEXT NOT NULL CHECK (match_method IN ('exact', 'normalized', 'ocr_fuzzy')),
    match_score REAL NOT NULL
);

CREATE TABLE IF NOT EXISTS extract.review_queue (
    review_id UUID PRIMARY KEY,
    doc_run_id UUID NOT NULL REFERENCES extract.extraction_runs(doc_run_id) ON DELETE CASCADE,
    doc_id CHAR(64) NOT NULL REFERENCES ingest_docs.documents(doc_id),
    schema_version TEXT NOT NULL,
    field_path TEXT NOT NULL,
    proposed_value JSONB,
    proposed_citation JSONB,
    reason_code TEXT NOT NULL,
    reason_detail TEXT NOT NULL,
    priority SMALLINT NOT NULL DEFAULT 3 CHECK (priority BETWEEN 1 AND 5),
    status TEXT NOT NULL DEFAULT 'pending' CHECK (status IN ('pending', 'resolved', 'dismissed')),
    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    UNIQUE (doc_id, schema_version, field_path)
);

CREATE INDEX IF NOT EXISTS idx_extract_runs_doc_id
    ON extract.extraction_runs (doc_id, started_at DESC);

CREATE INDEX IF NOT EXISTS idx_extract_verified_doc_id
    ON extract.verified_extractions (doc_id);

CREATE INDEX IF NOT EXISTS idx_extract_citations_extraction_id
    ON extract.citations (extraction_id);

CREATE INDEX IF NOT EXISTS idx_extract_review_queue_priority_status
    ON extract.review_queue (status, priority ASC, created_at ASC);

CREATE INDEX IF NOT EXISTS idx_extract_review_queue_reason_status
    ON extract.review_queue (reason_code, status);
