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


def list_issues(conn: psycopg.Connection, snapshot_id: int) -> list[tuple[int, str]]:
    return conn.execute("""
        SELECT i.number, i.title FROM repository_snapshots s
        JOIN issues i ON i.repository_id = s.repository_id
        WHERE s.id = %s AND i.state = 'open'
        ORDER BY i.updated_at DESC, i.number DESC LIMIT 10
    """, (snapshot_id,)).fetchall()


def issue_text(conn: psycopg.Connection, snapshot_id: int, number: int) -> str:
    row = conn.execute("""
        SELECT i.title, i.body FROM repository_snapshots s
        JOIN issues i ON i.repository_id = s.repository_id
        WHERE s.id = %s AND i.number = %s AND i.state = 'open'
    """, (snapshot_id, number)).fetchone()
    if row is None:
        raise ValueError(f"No cached open issue #{number} for snapshot {snapshot_id}.")
    title, body = row
    return title + "\n" + (body or "")


def locations(
    conn: psycopg.Connection, snapshot_id: int, ids: list[UUID]
) -> dict[UUID, Location]:
    rows = conn.execute("""
        SELECT c.chunk_id, f.path, c.symbol, c.start_line, c.end_line
        FROM files f JOIN chunks c ON c.file_id = f.id
        WHERE f.snapshot_id = %s AND c.chunk_id = ANY(%s::uuid[])
        UNION ALL
        SELECT d.chunk_id, f.path, d.heading, d.start_line, d.end_line
        FROM files f JOIN documentation_sections d ON d.file_id = f.id
        WHERE f.snapshot_id = %s AND d.chunk_id = ANY(%s::uuid[])
    """, (snapshot_id, ids, snapshot_id, ids)).fetchall()
    return {key: Location(path, label, start, end) for key, path, label, start, end in rows}
