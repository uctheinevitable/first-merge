"""Read open issues and source locations belonging to one snapshot."""

from dataclasses import dataclass
from uuid import UUID

import psycopg


@dataclass(frozen=True)
class Location:
    path: str
    label: str | None
    start_line: int
    end_line: int


def latest_snapshot(
    conn: psycopg.Connection, repository: str, number: int
) -> tuple[str, int | None] | None:
    """Distinguish a missing open issue from an issue awaiting indexing."""
    return conn.execute("""
        SELECT i.title, (
            SELECT s.id FROM repository_snapshots s
            WHERE s.repository_id = r.github_id
            ORDER BY s.created_at DESC, s.id DESC LIMIT 1
        )
        FROM repositories r JOIN issues i ON i.repository_id = r.github_id
        WHERE lower(r.full_name) = lower(%s) AND i.number = %s AND i.state = 'open'
    """, (repository, number)).fetchone()


def smallest_search(conn: psycopg.Connection) -> tuple[int, int]:
    """Choose a small live demo from each repository's latest indexed commit."""
    row = conn.execute("""
        WITH latest AS (
            SELECT DISTINCT ON (repository_id) id, repository_id
            FROM repository_snapshots
            ORDER BY repository_id, created_at DESC, id DESC
        )
        SELECT s.id, issue.number
        FROM latest s
        JOIN files f ON f.snapshot_id = s.id
        JOIN chunks c ON c.file_id = f.id
        CROSS JOIN LATERAL (
            SELECT i.number FROM issues i
            WHERE i.repository_id = s.repository_id AND i.state = 'open'
            ORDER BY i.updated_at DESC, i.number DESC LIMIT 1
        ) issue
        GROUP BY s.id, issue.number
        ORDER BY count(*), s.id LIMIT 1
    """).fetchone()
    if row is None:
        raise ValueError("Sync open issues and index Python code for the same repository first.")
    return row


def list_issues(conn: psycopg.Connection, snapshot_id: int) -> list[tuple[int, str]]:
    return conn.execute("""
        SELECT i.number, i.title FROM repository_snapshots s
        JOIN issues i ON i.repository_id = s.repository_id
        WHERE s.id = %s AND i.state = 'open'
        ORDER BY i.updated_at DESC, i.number DESC LIMIT 10
    """, (snapshot_id,)).fetchall()


@dataclass(frozen=True)
class Issue:
    repository: str
    commit_sha: str
    number: int
    title: str
    body: str

    @property
    def text(self) -> str:
        return self.title + "\n" + self.body


def load_issue(conn: psycopg.Connection, snapshot_id: int, number: int) -> Issue:
    row = conn.execute("""
        SELECT r.full_name, s.commit_sha, i.number, i.title, coalesce(i.body, '')
        FROM repository_snapshots s
        JOIN repositories r ON r.github_id = s.repository_id
        JOIN issues i ON i.repository_id = s.repository_id
        WHERE s.id = %s AND i.number = %s AND i.state = 'open'
    """, (snapshot_id, number)).fetchone()
    if row is None:
        raise ValueError(f"No cached open issue #{number} for snapshot {snapshot_id}.")
    return Issue(*row)


def sources(
    conn: psycopg.Connection, snapshot_id: int, ids: list[UUID]
) -> dict[UUID, tuple[Location, str]]:
    rows = conn.execute("""
        SELECT c.chunk_id, f.path, c.symbol, c.start_line, c.end_line, c.content
        FROM files f JOIN chunks c ON c.file_id = f.id
        WHERE f.snapshot_id = %s AND c.chunk_id = ANY(%s::uuid[])
        UNION ALL
        SELECT d.chunk_id, f.path, d.heading, d.start_line, d.end_line, d.content
        FROM files f JOIN documentation_sections d ON d.file_id = f.id
        WHERE f.snapshot_id = %s AND d.chunk_id = ANY(%s::uuid[])
    """, (snapshot_id, ids, snapshot_id, ids)).fetchall()
    return {
        key: (Location(path, label, start, end), content)
        for key, path, label, start, end, content in rows
    }
