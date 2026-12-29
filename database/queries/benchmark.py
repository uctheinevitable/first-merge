"""Measurements for an isolated, single-snapshot benchmark schema."""

import psycopg


def counts(conn: psycopg.Connection, snapshot_id: int) -> tuple[int, int, int]:
    row = conn.execute("""
        WITH selected AS (SELECT id FROM files WHERE snapshot_id = %s)
        SELECT (SELECT count(*) FROM selected),
               (SELECT count(*) FROM chunks JOIN selected ON file_id = selected.id),
               (SELECT count(*) FROM documentation_sections JOIN selected ON file_id = selected.id)
    """, (snapshot_id,)).fetchone()
    assert row is not None
    return row[0], row[1], row[2]


def storage_bytes(conn: psycopg.Connection) -> int:
    # Includes indexes and TOAST for these tables, excluding migration and issue tables.
    row = conn.execute("""
        SELECT pg_total_relation_size('repositories')
             + pg_total_relation_size('repository_snapshots')
             + pg_total_relation_size('files')
             + pg_total_relation_size('chunks')
             + pg_total_relation_size('documentation_sections')
    """).fetchone()
    assert row is not None
    return row[0]


FILE_ROWS = """
    SELECT id, path, content_hash FROM files WHERE snapshot_id = %s
"""

SOURCE_ROWS = """
    SELECT start_line, end_line, content_hash, content FROM chunks WHERE file_id = %s
    UNION ALL
    SELECT start_line, end_line, content_hash, content FROM documentation_sections WHERE file_id = %s
"""
