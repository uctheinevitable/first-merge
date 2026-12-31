"""PostgreSQL queries for the open issue cache."""

import psycopg


def fresh_count(conn: psycopg.Connection, full_name: str) -> int | None:
    """An empty repository is a valid cache hit. None means stale or missing."""
    row = conn.execute(
        """
        SELECT count(i.github_id)
        FROM repositories r
        LEFT JOIN issues i ON i.repository_id = r.github_id AND i.state = 'open'
        WHERE lower(r.full_name) = lower(%s)
          AND r.issues_synced_at > statement_timestamp() - interval '15 minutes'
        GROUP BY r.github_id
        """,
        (full_name,),
    ).fetchone()
    return row[0] if row else None


UPSERT_REPOSITORY = """
    INSERT INTO repositories (github_id, full_name)
    VALUES (%s, %s)
    ON CONFLICT (github_id) DO UPDATE SET full_name = EXCLUDED.full_name
"""

UPSERT_ISSUE = """
    WITH refreshed AS (
    INSERT INTO issues (
        github_id, repository_id, number, title, body, state,
        labels, assignees, created_at, updated_at
    ) VALUES (%s, %s, %s, %s, %s, 'open', %s, %s, %s, %s)
    ON CONFLICT (github_id) DO UPDATE SET
        repository_id = EXCLUDED.repository_id,
        number = EXCLUDED.number,
        title = EXCLUDED.title,
        body = EXCLUDED.body,
        state = 'open',
        labels = EXCLUDED.labels,
        assignees = EXCLUDED.assignees,
        updated_at = EXCLUDED.updated_at,
        pr_links_checked_at = NULL,
        closed_at = NULL,
        closing_commit_sha = NULL,
        history_checked_at = NULL
    WHERE issues.updated_at <= EXCLUDED.updated_at
    RETURNING github_id
    )
    -- A reopened issue no longer has a current closing PR. Retain ordinary links.
    DELETE FROM issue_pr_links WHERE closes_issue AND issue_id IN (SELECT github_id FROM refreshed)
"""

CLOSE_MISSING = """
    UPDATE issues SET state = 'closed', pr_links_checked_at = NULL
    WHERE repository_id = %s AND state = 'open'
      AND NOT (github_id = ANY(%s::bigint[]))
"""

MARK_UNLINKED = """
    UPDATE issues SET pr_links_checked_at = statement_timestamp()
    WHERE repository_id = %s AND github_id = ANY(%s::bigint[])
"""

MARK_SYNCED = """
    UPDATE repositories SET issues_synced_at = statement_timestamp()
    WHERE github_id = %s
"""
