"""Shared PostgreSQL isolation for sync and repository workflow tests."""

from collections.abc import Iterator

import psycopg
import pytest

from database.connection import connect
from database.migrate import migrate


@pytest.fixture
def db() -> Iterator[psycopg.Connection]:
    with connect(testing=True) as conn, conn.transaction(force_rollback=True):
        assert conn.info.dbname == "firstmerge_test"
        conn.execute("CREATE SCHEMA sync_test")
        conn.execute("SET LOCAL search_path TO sync_test")
        migrate(conn)
        yield conn
