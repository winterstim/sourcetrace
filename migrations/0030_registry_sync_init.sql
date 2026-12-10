CREATE SCHEMA IF NOT EXISTS registry_sync;

CREATE TABLE IF NOT EXISTS registry_sync.sync_status (
    run_id UUID PRIMARY KEY,
    source TEXT NOT NULL,
    status TEXT NOT NULL CHECK (status IN ('running', 'completed', 'partial', 'failed')),
    started_at TIMESTAMPTZ NOT NULL,
    finished_at TIMESTAMPTZ,
    entities_requested INT NOT NULL,
    entities_succeeded INT NOT NULL,
    entities_skipped_unchanged INT NOT NULL,
    entities_failed INT NOT NULL,
    facts_upserted INT NOT NULL,
    requests_made INT NOT NULL,
    rate_limit_429_count INT NOT NULL,
    error_summary TEXT,
    config_snapshot JSONB NOT NULL
);

CREATE TABLE IF NOT EXISTS registry_sync.companies (
    id BIGSERIAL PRIMARY KEY,
    source TEXT NOT NULL CHECK (source IN ('sec_edgar', 'companies_house')),
    external_id TEXT NOT NULL,
    legal_name TEXT NOT NULL,
    normalized_name TEXT NOT NULL,
    jurisdiction TEXT NOT NULL CHECK (jurisdiction IN ('US', 'UK')),
    status TEXT NOT NULL,
    company_type TEXT,
    sic_codes TEXT[],
    incorporation_date DATE,
    registered_country TEXT,
    registered_locality TEXT,
    source_url TEXT NOT NULL,
    raw_hash CHAR(64) NOT NULL,
    source_updated_at TIMESTAMPTZ,
    synced_at TIMESTAMPTZ NOT NULL,
    last_run_id UUID NOT NULL REFERENCES registry_sync.sync_status(run_id),
    UNIQUE (source, external_id)
);

CREATE INDEX IF NOT EXISTS idx_registry_sync_companies_normalized_name
    ON registry_sync.companies (normalized_name);

CREATE TABLE IF NOT EXISTS registry_sync.company_facts (
    id BIGSERIAL PRIMARY KEY,
    company_id BIGINT NOT NULL REFERENCES registry_sync.companies(id),
    taxonomy TEXT NOT NULL,
    concept TEXT NOT NULL,
    unit TEXT NOT NULL,
    val NUMERIC NOT NULL,
    accn TEXT NOT NULL,
    form TEXT NOT NULL,
    filed_date DATE NOT NULL,
    period_start DATE,
    period_end DATE NOT NULL,
    fiscal_year INT,
    fiscal_period TEXT,
    source_url TEXT NOT NULL,
    synced_at TIMESTAMPTZ NOT NULL,
    UNIQUE NULLS NOT DISTINCT (company_id, taxonomy, concept, unit, accn, period_start, period_end, form)
);

CREATE TABLE IF NOT EXISTS registry_sync.watermarks (
    source TEXT NOT NULL,
    entity_key TEXT NOT NULL,
    last_filed_date DATE,
    last_etag TEXT,
    last_payload_hash CHAR(64),
    last_synced_at TIMESTAMPTZ NOT NULL,
    last_run_id UUID NOT NULL,
    PRIMARY KEY (source, entity_key)
);
