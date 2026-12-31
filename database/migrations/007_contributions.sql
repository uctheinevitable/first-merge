-- Personal progress outlives the replaceable GitHub cache. Retain just enough
-- public metadata to identify the issue after its local index is deleted.
CREATE TABLE contributions (
    issue_id bigint PRIMARY KEY CHECK (issue_id > 0),
    repository text NOT NULL,
    number integer NOT NULL CHECK (number > 0),
    title text NOT NULL,
    stage smallint NOT NULL DEFAULT 0 CHECK (stage BETWEEN 0 AND 5),
    updated_at timestamptz NOT NULL DEFAULT clock_timestamp()
);

-- Each row records the stage entered, including the initial Exploring event.
-- Identity order breaks timestamp ties when several changes happen together.
CREATE TABLE contribution_history (
    id bigint GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
    issue_id bigint NOT NULL REFERENCES contributions ON DELETE CASCADE,
    stage smallint NOT NULL CHECK (stage BETWEEN 0 AND 5),
    changed_at timestamptz NOT NULL
);

CREATE INDEX contribution_history_by_issue ON contribution_history (issue_id, id DESC);
