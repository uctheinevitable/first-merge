-- Append new rates when prices change. Each completed attempt retains its
-- original price reference and estimate, independent of future list prices.
CREATE TABLE model_pricing (
    id bigint GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
    model text NOT NULL CHECK (btrim(model) <> ''),
    currency text NOT NULL CHECK (currency ~ '^[A-Z]{3}$'),
    input_per_million numeric(14,6) NOT NULL CHECK (input_per_million >= 0),
    output_per_million numeric(14,6) NOT NULL CHECK (output_per_million >= 0),
    source_url text NOT NULL,
    recorded_at timestamptz NOT NULL DEFAULT statement_timestamp(),
    UNIQUE (model, recorded_at)
);

-- Standard text generation. Output includes thinking tokens when reported.
INSERT INTO model_pricing (model, currency, input_per_million, output_per_million, source_url)
VALUES ('gemini-3.5-flash-lite', 'USD', 0.30, 2.50,
        'https://aistudio.google.com/docs/pricing#gemini-3.5-flash-lite');

CREATE TABLE briefs (
    id bigint GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
    snapshot_id bigint NOT NULL REFERENCES repository_snapshots ON DELETE CASCADE,
    issue_id bigint NOT NULL REFERENCES issues ON DELETE CASCADE,
    content_hash text NOT NULL CHECK (content_hash ~ '^[0-9a-f]{64}$'),
    model text NOT NULL CHECK (btrim(model) <> ''),
    prompt_version text NOT NULL CHECK (btrim(prompt_version) <> ''),
    owner_token uuid,
    reserved_until timestamptz,
    explanation jsonb,
    completed_at timestamptz,
    UNIQUE (snapshot_id, issue_id, content_hash, model, prompt_version),
    CHECK ((owner_token IS NULL) = (reserved_until IS NULL)),
    CHECK ((explanation IS NULL) = (completed_at IS NULL)),
    CHECK (explanation IS NULL OR
           (owner_token IS NULL AND jsonb_typeof(explanation) = 'array'
            AND jsonb_array_length(explanation) > 0))
);

-- Create one row before each network attempt, including retries. A process
-- crash leaves a visible pending attempt. Never store prompts or API keys.
CREATE TABLE llm_calls (
    id bigint GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
    brief_id bigint REFERENCES briefs ON DELETE SET NULL,
    purpose text NOT NULL CHECK (purpose IN ('brief', 'question', 'agent')),
    requested_model text NOT NULL CHECK (btrim(requested_model) <> ''),
    response_model text CHECK (btrim(response_model) <> ''),
    started_at timestamptz NOT NULL DEFAULT clock_timestamp(),
    outcome text NOT NULL DEFAULT 'pending'
        CHECK (outcome IN ('pending', 'success', 'failed', 'rate_limited', 'invalid')),
    latency_ms bigint CHECK (latency_ms >= 0),
    input_tokens bigint CHECK (input_tokens >= 0),
    output_tokens bigint CHECK (output_tokens >= 0),
    pricing_id bigint REFERENCES model_pricing,
    estimated_cost numeric(30,12) CHECK (estimated_cost >= 0),
    CHECK ((outcome = 'pending') = (latency_ms IS NULL)),
    CHECK (estimated_cost IS NULL OR
           (pricing_id IS NOT NULL AND input_tokens IS NOT NULL AND output_tokens IS NOT NULL))
);

CREATE INDEX llm_calls_by_brief ON llm_calls (brief_id, purpose);
