"""Sample data for the indexing migration, isolated by the db fixture."""

import psycopg
import pytest


def add_file(db: psycopg.Connection, commit: str, path: str) -> int:
    row = db.execute("""
        INSERT INTO files (snapshot_id, path, content_hash, chunker_version)
        SELECT id, %s, repeat('a', 64), 'v1' FROM repository_snapshots
        WHERE repository_id = 1 AND commit_sha = %s
        RETURNING id
    """, (path, commit)).fetchone()
    assert row is not None
    return row[0]


def test_snapshot_identity(db: psycopg.Connection) -> None:
    db.execute("INSERT INTO repositories VALUES (1, 'demo/project')")
    insert = "INSERT INTO repository_snapshots (repository_id, commit_sha) VALUES (1, %s)"
    with pytest.raises(psycopg.errors.CheckViolation), db.transaction():
        db.execute(insert, ("abc",))
    db.execute(insert, ("a" * 40,))
    with pytest.raises(psycopg.errors.UniqueViolation), db.transaction():
        db.execute(insert, ("a" * 40,))
    add_file(db, "a" * 40, "app.py")
    with pytest.raises(psycopg.errors.UniqueViolation), db.transaction():
        add_file(db, "a" * 40, "app.py")


def test_chunk_history(db: psycopg.Connection) -> None:
    db.execute("INSERT INTO repositories VALUES (1, 'demo/project')")
    db.execute("""
        INSERT INTO repository_snapshots (repository_id, commit_sha)
        VALUES (1, repeat('a', 40)), (1, repeat('b', 40))
    """)
    code = """
        INSERT INTO chunks (file_id, chunk_id, symbol, start_line, end_line,
                            content_hash, content)
        VALUES (%s, 'ee5cd306-3371-51ce-8722-63e36ddbf111', 'demo', %s, 1,
                repeat('a', 64), 'def demo(): pass')
    """
    for commit in ("a" * 40, "b" * 40):
        file_id = add_file(db, commit, "app.py")
        with pytest.raises(psycopg.errors.CheckViolation), db.transaction():
            db.execute(code, (file_id, 0))
        db.execute(code, (file_id, 1))
        with pytest.raises(psycopg.errors.UniqueViolation), db.transaction():
            db.execute(code, (file_id, 1))

    docs = add_file(db, "a" * 40, "README.md")
    section = """
        INSERT INTO documentation_sections (file_id, chunk_id, heading, start_line,
                                            end_line, content_hash, content)
        VALUES (%s, 'ee5cd306-3371-51ce-8722-63e36ddbf222', 'Setup', 2, %s,
                repeat('b', 64), '# Setup')
    """
    with pytest.raises(psycopg.errors.CheckViolation), db.transaction():
        db.execute(section, (docs, 1))
    db.execute(section, (docs, 2))
    db.execute("DELETE FROM repository_snapshots WHERE commit_sha = repeat('a', 40)")
    assert db.execute("SELECT count(*) FROM documentation_sections").fetchone() == (0,)
    assert db.execute("""
        SELECT s.commit_sha, f.path, c.symbol, c.start_line, c.end_line
        FROM chunks c JOIN files f ON f.id = c.file_id
        JOIN repository_snapshots s ON s.id = f.snapshot_id
    """).fetchall() == [("b" * 40, "app.py", "demo", 1, 1)]
