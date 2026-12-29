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
from database.queries import board, repositories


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
    client.unlinked_issues.return_value = {}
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
                      "Downloading open issues", "Checking pull request links", "Saving issues locally"]
    stages.clear()
    sync_issues(db, "demo/project", client=source(), progress=stages.append)
    assert stages == ["Checking local cache"]
    db.execute("INSERT INTO repositories (github_id, full_name) VALUES (43, 'demo/empty')")
    assert repositories.summaries() == [(43, "demo/empty", 0), (42, "demo/project", 1)]
    repositories.remove_local(42)
    assert repositories.summaries() == [(43, "demo/empty", 0)]
    assert db.execute("SELECT count(*) FROM issues").fetchone() == (0,)


def test_board_search_filters_and_order(db: psycopg.Connection, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(board, "connect", lambda: nullcontext(db))
    sync_issues(db, "demo/project", client=source(
        dict(ISSUE, title="Alpha", labels=[{"name": "bug"}, {"name": "Good First Issue"}]),
        dict(ISSUE, id=102, number=8, title="Zebra 100%", labels=[], assignees=[]),
        dict(ISSUE, id=103, number=9),
    ))
    db.execute("UPDATE issues SET state = 'closed' WHERE number = 9")
    db.execute("UPDATE issues SET updated_at = now() - interval '169 hours' WHERE number = 7")
    db.execute("UPDATE issues SET updated_at = now() WHERE number = 8")
    other = source()
    other.repository_issues.return_value = (
        {"id": 43, "full_name": "demo/other"}, iter([dict(ISSUE, id=104)]),
    )
    sync_issues(db, "demo/other", client=other)

    def numbers(q: str = "", beginner: bool = False, free: bool = False,
                recent: bool = False, sort: str = "active", repo: str = "DEMO/project") -> list[int]:
        return [i.number for i in board.open_issues(q, beginner, free, recent, sort, repo)]

    assert numbers() == [8, 7]
    assert numbers(sort="title") == [7, 8]
    assert numbers("#7", repo="") == [7, 7]
    assert numbers("7") == numbers("first", beginner=True) == [7]
    assert numbers("ZEBRA") == numbers("%") == numbers(free=True) == [8]
    assert numbers(recent=True) == [8]
    assert numbers(beginner=True, recent=True) == []


def test_board_pr_evidence(db: psycopg.Connection, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(board, "connect", lambda: nullcontext(db))
    client = source(ISSUE, dict(ISSUE, id=102, number=8))
    client.unlinked_issues.return_value = {101: ISSUE["updated_at"], 102: ISSUE["created_at"]}
    sync_issues(db, "demo/project", client=client)

    def statuses() -> dict[int, bool | None]:
        return {i.number: i.linked for i in board.open_issues("", False, False, False, "active", "")}

    assert statuses() == {7: False, 8: None}
    db.execute("UPDATE issues SET pr_links_checked_at = now() - interval '16 minutes'")
    assert statuses()[7] is None
    db.execute("INSERT INTO pull_requests VALUES (201, 42, 10, 'open', now())")
    db.execute("INSERT INTO issue_pr_links VALUES (101, 201)")
    assert statuses()[7] is True


def test_search_limit_preserves_issues(db: psycopg.Connection) -> None:
    client = source(ISSUE)
    client.unlinked_issues.side_effect = RateLimited(600)
    assert sync_issues(db, "demo/project", client=client) == SyncResult(1, False, True)
    assert db.execute("SELECT pr_links_checked_at FROM issues").fetchall() == [(None,)]
