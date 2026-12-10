CREATE SCHEMA IF NOT EXISTS llm_adapter;

CREATE TABLE IF NOT EXISTS llm_adapter.call_log (
    call_id UUID PRIMARY KEY,
    run_id UUID NOT NULL,
    caller_service TEXT NOT NULL,
    idempotency_key TEXT,
    attempt INT NOT NULL DEFAULT 1,
    provider TEXT NOT NULL,
    model TEXT NOT NULL,
    prompt_sha256 CHAR(64) NOT NULL,
    schema_name TEXT NOT NULL,
    status TEXT NOT NULL CHECK (status IN ('ok', 'refused', 'schema_error', 'rate_limited', 'error')),
    input_tokens INT,
    output_tokens INT,
    estimated_cost_usd NUMERIC(12, 6),
    latency_ms INT,
    error_type TEXT,
    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    UNIQUE (idempotency_key, attempt)
);

CREATE INDEX IF NOT EXISTS idx_call_log_run_id
    ON llm_adapter.call_log (run_id);
