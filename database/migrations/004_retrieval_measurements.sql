-- Optional one-to-one evidence for measured searches. Prior BM25 runs and
-- excluded issues have no measurements, so absence must not count as zero.
CREATE TABLE retrieval_measurements (
    result_id bigint PRIMARY KEY REFERENCES evaluation_results ON DELETE CASCADE,
    index_seconds double precision NOT NULL CHECK (index_seconds >= 0 AND index_seconds < 'Infinity'),
    peak_allocated_bytes bigint CHECK (peak_allocated_bytes >= 0),
    chunks integer NOT NULL CHECK (chunks > 0),
    encoded integer NOT NULL CHECK (encoded BETWEEN 0 AND chunks),
    truncated integer NOT NULL CHECK (truncated BETWEEN 0 AND chunks),
    query_omitted integer NOT NULL CHECK (query_omitted >= 0),
    -- Keep method-specific timing breakdowns and scratch sizes alongside the totals.
    details jsonb NOT NULL CHECK (jsonb_typeof(details) = 'object')
);
