-- Use GitHub's numeric IDs so repository renames preserve relationships.
CREATE TABLE repositories (
    github_id bigint PRIMARY KEY CHECK (github_id > 0),
    full_name text NOT NULL CHECK (full_name ~ '^[^/[:space:]]+/[^/[:space:]]+$'),
    -- Advance only after all pages of issues have been saved successfully.
    issues_synced_at timestamptz
);

CREATE UNIQUE INDEX repositories_full_name_key ON repositories (lower(full_name));

CREATE TABLE issues (
    github_id bigint PRIMARY KEY CHECK (github_id > 0),
    repository_id bigint NOT NULL REFERENCES repositories ON DELETE CASCADE,
    number integer NOT NULL CHECK (number > 0),
    title text NOT NULL,
    body text,
    state text NOT NULL CHECK (state IN ('open', 'closed')),
    labels text[] NOT NULL,
    assignees text[] NOT NULL,
    created_at timestamptz NOT NULL,
    updated_at timestamptz NOT NULL,
    -- NULL means link coverage is unknown, even if there are no link rows.
    pr_links_checked_at timestamptz,
    UNIQUE (repository_id, number)
);

CREATE INDEX issues_open_activity ON issues (repository_id, updated_at DESC)
    WHERE state = 'open';

CREATE TABLE pull_requests (
    github_id bigint PRIMARY KEY CHECK (github_id > 0),
    repository_id bigint NOT NULL REFERENCES repositories ON DELETE CASCADE,
    number integer NOT NULL CHECK (number > 0),
    state text NOT NULL CHECK (state IN ('open', 'closed')),
    updated_at timestamptz NOT NULL,
    UNIQUE (repository_id, number)
);

CREATE TABLE issue_pr_links (
    issue_id bigint REFERENCES issues ON DELETE CASCADE,
    pull_request_id bigint REFERENCES pull_requests ON DELETE CASCADE,
    PRIMARY KEY (issue_id, pull_request_id)
);

CREATE INDEX issue_pr_links_by_pr ON issue_pr_links (pull_request_id);
