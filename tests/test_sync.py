"""Sample data. Each test uses a temporary schema rolled back at exit."""

from collections.abc import Iterator
from contextlib import nullcontext
from unittest.mock import Mock

import psycopg
import pytest

from backend.ingest.github import GitHubClient, RateLimited, Record
from backend.ingest.sync import SyncResult, sync_issues
from database.connection import connect
from database.migrate import migrate
from database.queries import repositories


@pytest.fixture
def db() -> Iterator[psycopg.Connection]:
    with connect(testing=True) as conn, conn.transaction(force_rollback=True):
        assert conn.info.dbname == "firstmerge_test"
        conn.execute("CREATE SCHEMA sync_test")
        conn.execute("SET LOCAL search_path TO sync_test")
        migrate(conn)
        yield conn


REPO = {"id": 42, "full_name": "demo/project"}
ISSUE = {
    "id": 101, "number": 7, "title": "Sample data", "state": "open",
    "body": None, "labels": [{"name": "good first issue"}],
    "assignees": [{"login": "demo"}],
    "created_at": "2026-01-01T00:00:00Z", "updated_at": "2026-01-02T00:00:00Z",
}


def source(*items: Record) -> Mock:
    client = Mock(spec=GitHubClient)
    client.repository_issues.return_value = (REPO, iter(items))
    return client


def expire(db: psycopg.Connection) -> None:
    db.execute("UPDATE repositories SET issues_synced_at = now() - interval '16 minutes'")


def test_cached_refresh_skips_github(db: psycopg.Connection) -> None:
    client = source(ISSUE, ISSUE)
    assert sync_issues(db, "demo/project", client=client) == SyncResult(1, False)
    assert sync_issues(db, "Demo/Project", client=client) == SyncResult(1, True)
    client.repository_issues.assert_called_once_with("demo/project")
    assert db.execute("SELECT labels, assignees, body FROM issues").fetchone() == (
        ["good first issue"], ["demo"], None,
    )


def test_refresh_updates_closes_and_caches_empty_board(db: psycopg.Connection) -> None:
    sync_issues(db, "demo/project", client=source(ISSUE))
    db.execute("UPDATE issues SET pr_links_checked_at = now()")
    expire(db)
    changed = dict(ISSUE, title="Updated", labels=[], assignees=[])
    sync_issues(db, "demo/project", client=source(changed))
    assert db.execute(
        "SELECT title, labels, assignees, pr_links_checked_at FROM issues"
    ).fetchall() == [("Updated", [], [], None)]
    expire(db)
    client = source()
    assert sync_issues(db, "demo/project", client=client) == SyncResult(0, False)
    assert db.execute("SELECT state FROM issues").fetchall() == [("closed",)]
    assert sync_issues(db, "demo/project", client=client) == SyncResult(0, True)
    client.repository_issues.assert_called_once()


def test_incomplete_download_keeps_previous_cache(db: psycopg.Connection) -> None:
    def interrupted() -> Iterator[Record]:
        yield dict(ISSUE, title="Partial")
        raise RateLimited(600)

    sync_issues(db, "demo/project", client=source(ISSUE))
    expire(db)
    client = source()
    client.repository_issues.return_value = (REPO, interrupted())
    with pytest.raises(RateLimited):
        sync_issues(db, "demo/project", client=client)
    assert db.execute("SELECT title FROM issues").fetchall() == [("Sample data",)]
    assert sync_issues(db, "demo/project", client=source()).cache_hit is False


def test_failed_write_rolls_back_entire_refresh(db: psycopg.Connection) -> None:
    client = source(ISSUE, dict(ISSUE, id=102, number=0))
    with pytest.raises(psycopg.errors.CheckViolation):
        sync_issues(db, "demo/project", client=client)
    assert db.execute("SELECT count(*) FROM repositories").fetchone() == (0,)
    assert db.execute("SELECT count(*) FROM issues").fetchone() == (0,)


def test_repository_summary_and_removal(db: psycopg.Connection, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(repositories, "connect", lambda: nullcontext(db))
    stages: list[str] = []
    sync_issues(db, "demo/project", client=source(ISSUE), progress=stages.append)
    assert stages == ["Checking local cache", "Checking public repository",
                      "Downloading open issues", "Saving issues locally"]
    stages.clear()
    sync_issues(db, "demo/project", client=source(), progress=stages.append)
    assert stages == ["Checking local cache"]
    db.execute("INSERT INTO repositories (github_id, full_name) VALUES (43, 'demo/empty')")
    assert repositories.summaries() == [(43, "demo/empty", 0), (42, "demo/project", 1)]
    repositories.remove_local(42)
    assert repositories.summaries() == [(43, "demo/empty", 0)]
    assert db.execute("SELECT count(*) FROM issues").fetchone() == (0,)
