-- Each run describes one retrieval method on one versioned sample.
CREATE TABLE evaluation_runs (
    id bigint GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
    method text NOT NULL CHECK (btrim(method) <> ''),
    dataset text NOT NULL CHECK (btrim(dataset) <> ''),
    dataset_revision text NOT NULL CHECK (dataset_revision ~ '^[0-9a-f]{40}$'),
    split_name text NOT NULL CHECK (btrim(split_name) <> ''),
    manifest_sha256 text NOT NULL CHECK (manifest_sha256 ~ '^[0-9a-f]{64}$'),
    seed bigint NOT NULL,
    expected_count integer NOT NULL CHECK (expected_count > 0),
    -- Model revisions, checkpoint and retrieval options vary by method.
    settings jsonb NOT NULL CHECK (jsonb_typeof(settings) = 'object'),
    hardware jsonb NOT NULL CHECK (jsonb_typeof(hardware) = 'object'),
    status text NOT NULL DEFAULT 'running' CHECK (status IN ('running', 'completed', 'failed')),
    started_at timestamptz NOT NULL DEFAULT now(),
    finished_at timestamptz,
    CHECK ((status = 'running') = (finished_at IS NULL)),
    CHECK (finished_at >= started_at)
);

CREATE INDEX evaluation_runs_by_sample ON evaluation_runs (manifest_sha256, started_at DESC);

-- Store counts, not rounded percentages. A scored miss has zero hits and
-- a null first rank. Exclusions and failures must never look like misses.
CREATE TABLE evaluation_results (
    id bigint GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
    run_id bigint NOT NULL REFERENCES evaluation_runs ON DELETE CASCADE,
    instance_id text NOT NULL CHECK (btrim(instance_id) <> ''),
    repository text NOT NULL CHECK (btrim(repository) <> ''),
    base_commit text NOT NULL CHECK (base_commit ~ '^[0-9a-f]{40}$'),
    outcome text NOT NULL CHECK (outcome IN ('scored', 'no_target', 'error')),
    reason text CHECK (btrim(reason) <> ''),
    -- The writer supplies distinct original paths, before any rename.
    target_paths text[] NOT NULL,
    hits_at_5 integer,
    candidate_hits_at_50 integer,
    first_rank integer CHECK (first_rank >= 1),
    latency_ms double precision CHECK (latency_ms >= 0 AND latency_ms < 'Infinity'::double precision),
    UNIQUE (run_id, instance_id),
    CHECK (coalesce(array_ndims(target_paths), 1) = 1),
    CHECK (array_position(target_paths, NULL) IS NULL AND NOT ('' = ANY(target_paths))),
    -- PostgreSQL accepts UNKNOWN in CHECK constraints. Require each measured
    -- value explicitly so NULL cannot bypass a range check.
    CHECK (
        (outcome = 'scored' AND reason IS NULL AND cardinality(target_paths) > 0
         AND latency_ms IS NOT NULL
         AND hits_at_5 IS NOT NULL AND hits_at_5 BETWEEN 0 AND least(5, cardinality(target_paths))
         AND candidate_hits_at_50 IS NOT NULL
         AND candidate_hits_at_50 BETWEEN 0 AND least(50, cardinality(target_paths))
         AND ((hits_at_5 = 0 AND (first_rank IS NULL OR first_rank > 5))
              OR (hits_at_5 > 0 AND first_rank IS NOT NULL AND first_rank <= 6 - hits_at_5)))
        OR
        (outcome <> 'scored' AND reason IS NOT NULL
         AND (outcome = 'error' OR cardinality(target_paths) = 0)
         AND hits_at_5 IS NULL AND candidate_hits_at_50 IS NULL
         AND first_rank IS NULL AND latency_ms IS NULL)
    )
);

-- Snapshot cleanup must not erase historical evidence. Keep the stable UUID
-- and citation coordinates independently of the temporary indexed files.
CREATE TABLE retrieval_predictions (
    result_id bigint NOT NULL REFERENCES evaluation_results ON DELETE CASCADE,
    stage text NOT NULL CHECK (stage IN ('candidate', 'final')),
    position integer NOT NULL CHECK (position >= 1),
    chunk_id uuid NOT NULL,
    path text NOT NULL CHECK (btrim(path) <> ''),
    start_line integer NOT NULL CHECK (start_line >= 1),
    end_line integer NOT NULL CHECK (end_line >= start_line),
    score double precision NOT NULL CHECK (
        score > '-Infinity'::double precision AND score < 'Infinity'::double precision
    ),
    PRIMARY KEY (result_id, stage, position),
    UNIQUE (result_id, stage, chunk_id)
);
