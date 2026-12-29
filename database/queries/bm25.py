"""Read both search collections from the same PostgreSQL statement snapshot."""

from uuid import UUID

import psycopg


def collections(
    conn: psycopg.Connection, snapshot_id: int
) -> dict[str, list[tuple[UUID, str]]]:
    rows = conn.execute("""
        WITH selected AS (
            SELECT id, path FROM files WHERE snapshot_id = %s
        ), documents AS (
            SELECT 'code' AS kind, c.chunk_id, f.path, c.content
            FROM selected f JOIN chunks c ON c.file_id = f.id
            UNION ALL
            SELECT 'docs', d.chunk_id, f.path, d.content
            FROM selected f JOIN documentation_sections d ON d.file_id = f.id
        )
        SELECT kind, chunk_id, path, content
        FROM repository_snapshots s LEFT JOIN documents ON TRUE
        WHERE s.id = %s
        ORDER BY kind, chunk_id
    """, (snapshot_id, snapshot_id)).fetchall()
    if not rows:
        raise ValueError(f"Unknown snapshot ID {snapshot_id}.")

    # A real snapshot with no chunks yields one NULL row from the left join.
    result: dict[str, list[tuple[UUID, str]]] = {"code": [], "docs": []}
    for kind, chunk_id, path, content in rows:
        if kind is not None:
            result[kind].append((chunk_id, f"{path}\n{content}"))
    return result
