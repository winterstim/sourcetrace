CREATE SCHEMA IF NOT EXISTS mcp_bench;

CREATE TABLE IF NOT EXISTS mcp_bench.bench_runs (
    run_id UUID PRIMARY KEY,
    run_key TEXT NOT NULL UNIQUE,
    golden_set_id TEXT NOT NULL,
    runner_name TEXT NOT NULL CHECK (length(trim(runner_name)) > 0),
    client_version TEXT NOT NULL DEFAULT '',
    model_id TEXT NOT NULL,
    billing_mode TEXT NOT NULL CHECK (billing_mode IN ('subscription', 'api')),
    status TEXT NOT NULL CHECK (status IN ('running', 'completed', 'partial', 'failed')),
    config_hash TEXT NOT NULL,
    started_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    finished_at TIMESTAMPTZ
);

CREATE TABLE IF NOT EXISTS mcp_bench.doc_results (
    result_id UUID PRIMARY KEY,
    run_id UUID NOT NULL REFERENCES mcp_bench.bench_runs(run_id) ON DELETE CASCADE,
    doc_id CHAR(64) NOT NULL,
    status TEXT NOT NULL CHECK (status IN ('verified', 'refused', 'timeout', 'error')),
    attempts INT NOT NULL DEFAULT 0 CHECK (attempts >= 0),
    refusal_count INT NOT NULL DEFAULT 0 CHECK (refusal_count >= 0),
    accuracy_score NUMERIC(5, 4),
    verified_citation_rate NUMERIC(5, 4),
    mean_iou NUMERIC(5, 4),
    latency_ms INT NOT NULL DEFAULT 0 CHECK (latency_ms >= 0),
    input_tokens INT NOT NULL DEFAULT 0 CHECK (input_tokens >= 0),
    output_tokens INT NOT NULL DEFAULT 0 CHECK (output_tokens >= 0),
    cost_usd NUMERIC(10, 6) NOT NULL DEFAULT 0,
    extracted_json JSONB NOT NULL DEFAULT '{}'::jsonb,
    error_detail TEXT,
    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    UNIQUE (run_id, doc_id)
);

CREATE TABLE IF NOT EXISTS mcp_bench.tool_events (
    event_id UUID PRIMARY KEY,
    run_id UUID NOT NULL REFERENCES mcp_bench.bench_runs(run_id) ON DELETE CASCADE,
    doc_id CHAR(64) NOT NULL,
    seq INT NOT NULL CHECK (seq >= 1),
    tool_name TEXT NOT NULL,
    accepted BOOLEAN,
    reason_code TEXT,
    duration_ms INT NOT NULL DEFAULT 0 CHECK (duration_ms >= 0),
    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    UNIQUE (run_id, doc_id, seq)
);

CREATE INDEX IF NOT EXISTS idx_mcp_bench_doc_results_run_id
    ON mcp_bench.doc_results (run_id);

CREATE INDEX IF NOT EXISTS idx_mcp_bench_doc_results_doc_id
    ON mcp_bench.doc_results (doc_id);

CREATE INDEX IF NOT EXISTS idx_mcp_bench_tool_events_run_doc
    ON mcp_bench.tool_events (run_id, doc_id, seq);
