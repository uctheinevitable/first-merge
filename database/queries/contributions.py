"""Local manual tracking. Neither GitHub activity nor cache refreshes advance stages."""

from dataclasses import dataclass, field
from datetime import datetime

import psycopg


# Persisted positions are stable. Reordering these labels would require a migration.
STATES = ("Exploring", "Claimed", "Reproducing", "Fixing", "PR open", "Merged")


@dataclass(frozen=True)
class Tracking:
    """The GitHub issue identity and any existing stage for a live brief."""

    issue_id: int
    stage: int | None


@dataclass(frozen=True)
class Contribution:
    issue_id: int
    repository: str
    number: int
    title: str
    stage: int
    state: str | None
    history: list[tuple[int, datetime]] = field(default_factory=list)


def tracking(conn: psycopg.Connection, snapshot_id: int, number: int) -> Tracking | None:
    """Issue numbers are unique only within the repository owning the snapshot."""
    with conn.transaction():
        row = conn.execute("""
            SELECT i.github_id, c.stage FROM repository_snapshots s
            JOIN issues i ON i.repository_id = s.repository_id
            LEFT JOIN contributions c ON c.issue_id = i.github_id
            WHERE s.id = %s AND i.number = %s AND i.state = 'open'
        """, (snapshot_id, number)).fetchone()
    return Tracking(*row) if row else None


def start(conn: psycopg.Connection, issue_id: int) -> Tracking | None:
    """Only the first click adds an Exploring event. Repeated clicks preserve progress."""
    with conn.transaction():
        conn.execute("""
            WITH added AS (
                INSERT INTO contributions (issue_id, repository, number, title)
                SELECT i.github_id, r.full_name, i.number, i.title
                FROM issues i JOIN repositories r ON r.github_id = i.repository_id
                WHERE i.github_id = %s AND i.state = 'open'
                ON CONFLICT (issue_id) DO NOTHING
                RETURNING issue_id, stage, updated_at
            )
            INSERT INTO contribution_history (issue_id, stage, changed_at)
            SELECT issue_id, stage, updated_at FROM added
        """, (issue_id,))
        row = conn.execute("SELECT stage FROM contributions WHERE issue_id = %s",
                           (issue_id,)).fetchone()
    return Tracking(issue_id, row[0]) if row else None


def listing(conn: psycopg.Connection, issue_id: int | None = None) -> list[Contribution]:
    """Use current metadata when available. A missing cache entry is not a closed issue."""
    rows = conn.execute("""
        SELECT c.issue_id, coalesce(r.full_name, c.repository), coalesce(i.number, c.number),
               coalesce(i.title, c.title), c.stage, i.state, h.stage, h.changed_at
        FROM contributions c
        JOIN contribution_history h ON h.issue_id = c.issue_id
        LEFT JOIN issues i ON i.github_id = c.issue_id
        LEFT JOIN repositories r ON r.github_id = i.repository_id
        WHERE %s::bigint IS NULL OR c.issue_id = %s::bigint
        ORDER BY c.updated_at DESC, c.issue_id, h.id DESC
    """, (issue_id, issue_id)).fetchall()
    items: dict[int, Contribution] = {}
    for key, repo, number, title, stage, state, entered, timestamp in rows:
        if key not in items:
            items[key] = Contribution(key, repo, number, title, stage, state)
        items[key].history.append((entered, timestamp))
    return list(items.values())


def change(conn: psycopg.Connection, issue_id: int, stage: int) -> Contribution | None:
    """Allow manual corrections in either direction. Record only actual changes."""
    if not 0 <= stage < len(STATES):
        raise ValueError("Unknown contribution stage.")
    with conn.transaction():
        conn.execute("""
            WITH changed AS (
                UPDATE contributions SET stage = %s, updated_at = clock_timestamp()
                WHERE issue_id = %s AND stage <> %s
                RETURNING issue_id, stage, updated_at
            )
            INSERT INTO contribution_history (issue_id, stage, changed_at)
            SELECT issue_id, stage, updated_at FROM changed
        """, (stage, issue_id, stage))
        rows = listing(conn, issue_id)
    return rows[0] if rows else None
