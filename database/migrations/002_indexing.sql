CREATE TABLE repository_snapshots (
    id bigint GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
    repository_id bigint NOT NULL REFERENCES repositories ON DELETE CASCADE,
    commit_sha text NOT NULL CHECK (commit_sha ~ '^[0-9a-f]{40}$'),
    created_at timestamptz NOT NULL DEFAULT now(),
    UNIQUE (repository_id, commit_sha)
);

CREATE TABLE files (
    id bigint GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
    snapshot_id bigint NOT NULL REFERENCES repository_snapshots ON DELETE CASCADE,
    path text NOT NULL CHECK (btrim(path) <> ''),
    content_hash text NOT NULL CHECK (content_hash ~ '^[0-9a-f]{64}$'),
    chunker_version text NOT NULL CHECK (btrim(chunker_version) <> ''),
    UNIQUE (snapshot_id, path)
);

CREATE INDEX files_by_content ON files (content_hash, chunker_version);

-- UUIDv5 identifies content at a location. The same ID can recur across commits.
-- Line ranges are one-based and inclusive, including single-line definitions.
CREATE TABLE chunks (
    file_id bigint REFERENCES files ON DELETE CASCADE,
    chunk_id uuid NOT NULL,
    symbol text NOT NULL CHECK (btrim(symbol) <> ''),
    start_line integer NOT NULL CHECK (start_line >= 1),
    end_line integer NOT NULL CHECK (end_line >= start_line),
    content_hash text NOT NULL CHECK (content_hash ~ '^[0-9a-f]{64}$'),
    content text NOT NULL,
    PRIMARY KEY (file_id, chunk_id)
);

CREATE TABLE documentation_sections (
    file_id bigint REFERENCES files ON DELETE CASCADE,
    chunk_id uuid NOT NULL,
    -- Text before the first heading has no heading of its own.
    heading text,
    start_line integer NOT NULL CHECK (start_line >= 1),
    end_line integer NOT NULL CHECK (end_line >= start_line),
    content_hash text NOT NULL CHECK (content_hash ~ '^[0-9a-f]{64}$'),
    content text NOT NULL,
    PRIMARY KEY (file_id, chunk_id)
);
