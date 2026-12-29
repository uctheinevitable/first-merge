"""Refresh a public repository's open issues without publishing partial pages."""

from collections.abc import Callable
from dataclasses import dataclass
from datetime import datetime

import psycopg

from backend.ingest.github import GitHubClient, GitHubError, Record
from database.queries import issues as sql


@dataclass(frozen=True)
class SyncResult:
    open_issues: int
    cache_hit: bool
    check_failed: bool = False


def _issue_row(repo_id: int, item: Record) -> tuple:
    if item["state"] != "open" or "pull_request" in item:
        raise GitHubError("Expected an open issue.")
    return (
        item["id"], repo_id, item["number"], item["title"], item["body"],
        [label["name"] for label in item["labels"]],
        [user["login"] for user in item["assignees"]],
        datetime.fromisoformat(item["created_at"]),
        datetime.fromisoformat(item["updated_at"]),
    )


def sync_issues(
    conn: psycopg.Connection, full_name: str, *, client: GitHubClient | None = None,
    progress: Callable[[str], None] | None = None,
) -> SyncResult:
    if progress:
        progress("Checking local cache")
    with conn.transaction():
        count = sql.fresh_count(conn, full_name)
        if count is not None:
            return SyncResult(count, cache_hit=True)

    # Finish pagination before opening the write transaction, including retries.
    if progress:
        progress("Checking public repository")
    github = client or GitHubClient()
    repo, items = github.repository_issues(full_name)
    if progress:
        progress("Downloading open issues")
    try:
        repo_id = repo["id"]
        name = repo["full_name"]
        rows = {item["id"]: _issue_row(repo_id, item) for item in items}
    except (KeyError, TypeError, ValueError):
        raise GitHubError("Incomplete GitHub repository or issue data.") from None

    checked: list[int] = []
    check_failed = False
    if rows:
        if progress:
            progress("Checking pull request links")
        try:
            matches = github.unlinked_issues(full_name)
            # Search can lag behind the issues API. Require the same revision.
            checked = [
                issue_id for issue_id, row in rows.items()
                if issue_id in matches and datetime.fromisoformat(matches[issue_id]) == row[-1]
            ]
        except (GitHubError, ValueError):
            # An unavailable optional filter must not discard the open issue list.
            check_failed = True
    if progress:
        progress("Saving issues locally")
    with conn.transaction():
        # The upsert locks this repository until commit. Another refresh may
        # have finished while we were downloading the pages.
        conn.execute(sql.UPSERT_REPOSITORY, (repo_id, name))
        count = sql.fresh_count(conn, name)
        if count is not None:
            return SyncResult(count, cache_hit=True)
        with conn.cursor() as cursor:
            if rows:
                cursor.executemany(sql.UPSERT_ISSUE, rows.values())
        conn.execute(sql.CLOSE_MISSING, (repo_id, list(rows)))
        if checked:
            conn.execute(sql.MARK_UNLINKED, (repo_id, checked))
        conn.execute(sql.MARK_SYNCED, (repo_id,))
    return SyncResult(len(rows), cache_hit=False, check_failed=check_failed)
