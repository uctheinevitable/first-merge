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
