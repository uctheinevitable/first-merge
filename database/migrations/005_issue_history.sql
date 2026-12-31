-- A board refresh infers closure from absence. Only an explicit GitHub
-- history lookup supplies the closure time and a completed check.
ALTER TABLE issues
    ADD COLUMN closed_at timestamptz,
    ADD COLUMN history_checked_at timestamptz,
    ADD COLUMN closing_commit_sha text CHECK (closing_commit_sha ~ '^[0-9a-f]{40}$');

ALTER TABLE pull_requests
    ADD COLUMN title text,
    ADD COLUMN merged_at timestamptz,
    ADD COLUMN merge_commit_sha text CHECK (merge_commit_sha ~ '^[0-9a-f]{40}$');

-- Ordinary links remain useful for the open board. Only an exact closing
-- commit match qualifies as a historical fix.
ALTER TABLE issue_pr_links ADD COLUMN closes_issue boolean NOT NULL DEFAULT false;

CREATE INDEX issues_history ON issues (repository_id, closed_at DESC)
    WHERE state = 'closed' AND history_checked_at IS NOT NULL;
