"""Coordinate explanation generation without holding database locks during HTTP."""

from dataclasses import dataclass
from uuid import UUID, uuid4

import psycopg
from psycopg.types.json import Jsonb

from database.queries.retrieval import Issue


@dataclass(frozen=True)
class Reservation:
    """Only a caller with a token may generate. No token and no result means busy."""

    brief_id: int
    digest: str
    token: UUID | None
    explanation: object | None


def lookup(
    conn: psycopg.Connection, snapshot_id: int, number: int, digest: str, model: str,
    versions: list[str],
) -> tuple[int, str, object] | None:
    """Read the preferred completed version without reserving a slot or generating text."""
    with conn.transaction():
        return conn.execute("""
            SELECT b.id, b.prompt_version, b.explanation FROM briefs b
            JOIN issues i ON i.github_id = b.issue_id
            WHERE b.snapshot_id = %s AND i.number = %s AND i.state = 'open'
              AND b.content_hash = %s AND b.model = %s AND b.completed_at IS NOT NULL
              AND b.prompt_version = ANY(%s::text[])
            ORDER BY array_position(%s::text[], b.prompt_version) LIMIT 1
        """, (snapshot_id, number, digest, model, versions, versions)).fetchone()


def in_progress(conn: psycopg.Connection, snapshot_id: int, number: int) -> bool:
    """Surface positive evidence of activity. Missing links cannot establish availability."""
    with conn.transaction():
        row = conn.execute("""
            SELECT cardinality(i.assignees) > 0 OR EXISTS (
                SELECT 1 FROM issue_pr_links l JOIN pull_requests p ON p.github_id = l.pull_request_id
                WHERE l.issue_id = i.github_id AND p.state = 'open'
            )
            FROM repository_snapshots s JOIN issues i ON i.repository_id = s.repository_id
            WHERE s.id = %s AND i.number = %s AND i.state = 'open'
        """, (snapshot_id, number)).fetchone()
        return bool(row and row[0])


def reserve(
    conn: psycopg.Connection, snapshot_id: int, issue: Issue, digest: str,
    model: str, prompt_version: str, *, claim_generation: bool = True,
) -> Reservation:
    """Check the current revision. Questions need an accounting ID but never own generation."""
    with conn.transaction():
        row = conn.execute("""
            SELECT i.github_id FROM issues i
            JOIN repository_snapshots s ON s.repository_id = i.repository_id
            JOIN repositories r ON r.github_id = i.repository_id
            WHERE s.id = %s AND s.commit_sha = %s AND r.full_name = %s
              AND i.number = %s AND i.state = 'open' AND i.title = %s
              AND coalesce(i.body, '') = %s
            FOR UPDATE OF i
        """, (snapshot_id, issue.commit_sha, issue.repository, issue.number,
              issue.title, issue.body)).fetchone()
        if row is None:
            raise ValueError("Issue or snapshot changed. Rebuild the brief.")
        key = (snapshot_id, row[0], digest, model, prompt_version)
        conn.execute("""
            INSERT INTO briefs (snapshot_id, issue_id, content_hash, model, prompt_version)
            VALUES (%s, %s, %s, %s, %s) ON CONFLICT DO NOTHING
        """, key)
        current = conn.execute("""
            SELECT id, explanation, reserved_until > clock_timestamp()
            FROM briefs WHERE snapshot_id = %s AND issue_id = %s AND content_hash = %s
              AND model = %s AND prompt_version = %s FOR UPDATE
        """, key).fetchone()
        assert current is not None
        brief_id, explanation, busy = current
        if not claim_generation or explanation is not None or busy:
            return Reservation(brief_id, digest, None, explanation)
        token = uuid4()
        conn.execute("""
            UPDATE briefs SET owner_token = %s, reserved_until = clock_timestamp() + interval '5 minutes'
            WHERE id = %s
        """, (token, brief_id))
        return Reservation(brief_id, digest, token, None)


def finish(conn: psycopg.Connection, slot: Reservation, claims: list[dict[str, object]] | None) -> None:
    """Publish validated claims or release on failure. A replaced owner cannot overwrite a hit."""
    with conn.transaction():
        row = conn.execute("""
            UPDATE briefs SET explanation = %s, owner_token = NULL, reserved_until = NULL,
                completed_at = CASE WHEN %s THEN clock_timestamp() END
            WHERE id = %s AND owner_token = %s RETURNING id
        """, (Jsonb(claims) if claims is not None else None, claims is not None,
              slot.brief_id, slot.token)).fetchone()
        if row is None:
            raise ValueError("Brief reservation is no longer owned by this request.")
