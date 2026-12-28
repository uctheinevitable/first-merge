from pathlib import Path

import psycopg
import pytest

from database.connection import connect
from database.migrate import migrate


def test_migrations(tmp_path: Path) -> None:
    with connect(testing=True) as conn, conn.transaction(force_rollback=True):
        assert conn.info.dbname == "firstmerge_test"
        conn.execute("CREATE SCHEMA migration_test")
        conn.execute("SET LOCAL search_path TO migration_test")
        (tmp_path / "2_create.sql").write_text("CREATE TABLE example (id int)")
        (tmp_path / "10_insert.sql").write_text("INSERT INTO example VALUES (1)")
        assert migrate(conn, tmp_path) == 2
        assert migrate(conn, tmp_path) == 0
        assert conn.execute("SELECT id FROM example").fetchall() == [(1,)]

        (tmp_path / "11_update.sql").write_text("UPDATE example SET id = 2")
        (tmp_path / "12_fail.sql").write_text("SELECT 1 / 0")
        with pytest.raises(psycopg.errors.DivisionByZero):
            migrate(conn, tmp_path)
        assert conn.execute("SELECT id FROM example").fetchall() == [(1,)]
        assert conn.execute("SELECT count(*) FROM schema_migrations").fetchone() == (2,)


def test_github_schema() -> None:
    with connect(testing=True) as conn, conn.transaction(force_rollback=True):
        assert conn.info.dbname == "firstmerge_test"
        conn.execute("CREATE SCHEMA github_schema_test")
        conn.execute("SET LOCAL search_path TO github_schema_test")
        migrate(conn)
        assert migrate(conn) == 0

        # Sample data
        conn.execute("""
            INSERT INTO repositories (github_id, full_name)
            VALUES (1, 'demo/one'), (2, 'demo/two')
        """)
        insert_issue = """
            INSERT INTO issues (github_id, repository_id, number, title, state,
                                labels, assignees, created_at, updated_at)
            VALUES (%s, %s, 7, 'Sample data', 'open', '{}', '{}', now(), now())
        """
        conn.execute(insert_issue, (10, 1))
        conn.execute(insert_issue, (11, 2))
        with pytest.raises(psycopg.errors.UniqueViolation), conn.transaction():
            conn.execute(insert_issue, (12, 1))
        assert conn.execute(
            "SELECT pr_links_checked_at FROM issues WHERE github_id = 10"
        ).fetchone() == (None,)
        with pytest.raises(psycopg.errors.ForeignKeyViolation), conn.transaction():
            conn.execute("INSERT INTO issue_pr_links VALUES (10, 99)")
        conn.execute("""
            INSERT INTO pull_requests (github_id, repository_id, number, state, updated_at)
            VALUES (20, 1, 8, 'open', now())
        """)
        conn.execute("INSERT INTO issue_pr_links VALUES (10, 20)")
        conn.execute("DELETE FROM repositories WHERE github_id = 1")
        assert conn.execute("SELECT github_id FROM issues").fetchall() == [(11,)]
        assert conn.execute("SELECT * FROM issue_pr_links").fetchall() == []
