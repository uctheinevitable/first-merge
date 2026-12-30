"""SQL for one snapshot. The caller owns the transaction."""

import psycopg


def snapshot_identity(conn: psycopg.Connection, snapshot_id: int) -> tuple[int, str, str]:
    """Recover the original repository and exact commit for offline reindexing."""
    row = conn.execute("""
        SELECT s.repository_id, r.full_name, s.commit_sha
        FROM repository_snapshots s JOIN repositories r ON r.github_id = s.repository_id
        WHERE s.id = %s
    """, (snapshot_id,)).fetchone()
    if row is None:
        raise ValueError(f"Unknown snapshot ID {snapshot_id}.")
    return row


def begin_snapshot(conn: psycopg.Connection, repo_id: int, name: str, sha: str) -> int:
    # Indexing must never refresh the issue cache or overwrite a repository rename.
    conn.execute("""
        INSERT INTO repositories (github_id, full_name) VALUES (%s, %s)
        ON CONFLICT (github_id) DO NOTHING
    """, (repo_id, name))
    row = conn.execute("""
        INSERT INTO repository_snapshots (repository_id, commit_sha) VALUES (%s, %s)
        ON CONFLICT (repository_id, commit_sha) DO UPDATE
            SET commit_sha = EXCLUDED.commit_sha
        RETURNING id
    """, (repo_id, sha)).fetchone()
    # The upsert holds the snapshot row lock until commit, serializing repeat runs.
    assert row is not None
    return row[0]


def existing_files(conn: psycopg.Connection, snapshot_id: int) -> dict[str, tuple[str, str]]:
    rows = conn.execute("""
        SELECT path, content_hash, chunker_version FROM files WHERE snapshot_id = %s
    """, (snapshot_id,))
    return {path: (digest, version) for path, digest, version in rows}


def save_file(
    conn: psycopg.Connection, snapshot_id: int, path: str, digest: str, version: str
) -> int:
    row = conn.execute("""
        INSERT INTO files (snapshot_id, path, content_hash, chunker_version)
        VALUES (%s, %s, %s, %s)
        ON CONFLICT (snapshot_id, path) DO UPDATE
            SET content_hash = EXCLUDED.content_hash, chunker_version = EXCLUDED.chunker_version
        RETURNING id
    """, (snapshot_id, path, digest, version)).fetchone()
    assert row is not None
    return row[0]


INSERT_CODE = """
    INSERT INTO chunks (file_id, chunk_id, symbol, start_line, end_line, content_hash, content)
    VALUES (%s, %s, %s, %s, %s, %s, %s)
"""

INSERT_DOCS = """
    INSERT INTO documentation_sections
        (file_id, chunk_id, heading, start_line, end_line, content_hash, content)
    VALUES (%s, %s, %s, %s, %s, %s, %s)
"""


def remove_stale(conn: psycopg.Connection, snapshot_id: int, paths: list[str]) -> None:
    if paths:
        conn.execute(
            "DELETE FROM files WHERE snapshot_id = %s AND path = ANY(%s)",
            (snapshot_id, paths),
        )
