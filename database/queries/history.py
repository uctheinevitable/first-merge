"""Persist one checked closure and its verified fixes in a short transaction."""

from dataclasses import dataclass
from datetime import datetime

import psycopg

from database.queries.issues import UPSERT_REPOSITORY


@dataclass(frozen=True)
class ClosedIssue:
    github_id: int
    number: int
    title: str
    body: str | None
    labels: list[str]
    assignees: list[str]
    created_at: datetime
    updated_at: datetime
    closed_at: datetime


@dataclass(frozen=True)
class MergedPull:
    github_id: int
    number: int
    title: str
    updated_at: datetime
    merged_at: datetime


def cached(conn: psycopg.Connection, repo_id: int, issue: ClosedIssue) -> bool:
    """Reuse positive and negative checks for one revision, allowing for GitHub indexing lag."""
    with conn.transaction():
        return conn.execute("""
            SELECT 1 FROM issues WHERE repository_id = %s AND github_id = %s
              AND state = 'closed' AND updated_at = %s AND closed_at = %s
              AND history_checked_at > statement_timestamp() - interval '24 hours'
        """, (repo_id, issue.github_id, issue.updated_at, issue.closed_at)).fetchone() is not None


def save(
    conn: psycopg.Connection, repo_id: int, name: str, issue: ClosedIssue,
    sha: str | None, pulls: list[MergedPull],
) -> bool:
    """Replace only closure evidence. Never overwrite a newer board revision."""
    if pulls and not sha:
        raise ValueError("A verified fix requires a closing commit.")
    with conn.transaction():
        conn.execute(UPSERT_REPOSITORY, (repo_id, name))
        changed = conn.execute("""
            INSERT INTO issues (github_id, repository_id, number, title, body, state,
                labels, assignees, created_at, updated_at, closed_at, closing_commit_sha,
                history_checked_at)
            VALUES (%s, %s, %s, %s, %s, 'closed', %s, %s, %s, %s, %s, %s, statement_timestamp())
            ON CONFLICT (github_id) DO UPDATE SET
                number = EXCLUDED.number, title = EXCLUDED.title, body = EXCLUDED.body,
                state = 'closed', labels = EXCLUDED.labels, assignees = EXCLUDED.assignees,
                updated_at = EXCLUDED.updated_at, closed_at = EXCLUDED.closed_at,
                closing_commit_sha = EXCLUDED.closing_commit_sha,
                history_checked_at = EXCLUDED.history_checked_at, pr_links_checked_at = NULL
            WHERE issues.repository_id = EXCLUDED.repository_id
              AND (issues.updated_at < EXCLUDED.updated_at OR
                  (issues.updated_at = EXCLUDED.updated_at AND issues.state = 'closed'))
            RETURNING github_id
        """, (issue.github_id, repo_id, issue.number, issue.title, issue.body, issue.labels,
              issue.assignees, issue.created_at, issue.updated_at, issue.closed_at, sha)).fetchone()
        if not changed:
            return False
        conn.execute("DELETE FROM issue_pr_links WHERE issue_id = %s AND closes_issue",
                     (issue.github_id,))
        for pull in pulls:
            conn.execute("""
                INSERT INTO pull_requests (github_id, repository_id, number, state,
                    updated_at, title, merged_at, merge_commit_sha)
                VALUES (%s, %s, %s, 'closed', %s, %s, %s, %s)
                ON CONFLICT (github_id) DO UPDATE SET state = 'closed',
                    updated_at = EXCLUDED.updated_at, title = EXCLUDED.title,
                    merged_at = EXCLUDED.merged_at, merge_commit_sha = EXCLUDED.merge_commit_sha
            """, (pull.github_id, repo_id, pull.number, pull.updated_at, pull.title,
                  pull.merged_at, sha))
            conn.execute("""
                INSERT INTO issue_pr_links (issue_id, pull_request_id, closes_issue)
                VALUES (%s, %s, true)
                ON CONFLICT (issue_id, pull_request_id) DO UPDATE SET closes_issue = true
            """, (issue.github_id, pull.github_id))
    return True


def fixes(conn: psycopg.Connection, repo_id: int, ids: list[int]) -> list[tuple[int, int, str]]:
    """Restrict the preview to current, same-repository closures in this batch."""
    with conn.transaction():
        return conn.execute("""
            SELECT i.number, p.number, p.title
            FROM issues i JOIN issue_pr_links l ON l.issue_id = i.github_id
            JOIN pull_requests p ON p.github_id = l.pull_request_id
            WHERE i.repository_id = %s AND i.github_id = ANY(%s::bigint[])
              AND i.state = 'closed' AND i.history_checked_at IS NOT NULL AND l.closes_issue
              AND p.repository_id = i.repository_id AND p.merged_at IS NOT NULL
              AND p.state = 'closed' AND p.merge_commit_sha = i.closing_commit_sha
            ORDER BY i.closed_at DESC, i.number, p.number
        """, (repo_id, ids)).fetchall()
