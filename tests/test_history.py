"""Sample data. Exercise real pagination and PostgreSQL with a mocked GitHub transport."""

from unittest.mock import Mock

import psycopg
import pytest

from backend.ingest.github import GitHubError, RateLimited
from backend.ingest.history import sync_history
from backend.ingest.history_source import HistoryClient
from backend.ingest.sync import sync_issues
from database.queries import history, indexing


NAME = "demo/project"
REPO = {"id": 42, "full_name": NAME, "visibility": "public"}
WHEN = "2026-01-03T12:00:00Z"
SHA = "a" * 40
ISSUE = {
    "id": 101, "number": 7, "state": "closed", "title": "Sample data", "body": None,
    "labels": [], "assignees": [], "created_at": "2026-01-01T00:00:00Z",
    "updated_at": WHEN, "closed_at": WHEN,
}
EVENT = {"event": "closed", "created_at": WHEN, "commit_id": SHA}
PULL = {
    "id": 201, "number": 9, "title": "Fix sample", "state": "closed", "merged_at": WHEN,
    "updated_at": WHEN, "merge_commit_sha": SHA, "base": {"repo": {"id": 42}},
}


@pytest.fixture
def api(monkeypatch: pytest.MonkeyPatch) -> Mock:
    transport = Mock()
    monkeypatch.setattr(HistoryClient, "_get", transport)
    return transport


def test_pages_and_exact_merge_only(db: psycopg.Connection, api: Mock) -> None:
    next_page = '<https://invalid.example/>; rel="next"'
    api.side_effect = [
        (REPO, ""), ([{"pull_request": {}}], next_page), ([ISSUE, ISSUE], ""),
        ([{"event": "referenced"}, dict(EVENT, created_at=ISSUE["created_at"])], next_page),
        ([EVENT], ""), ([
            dict(PULL, id=202, merged_at=None), dict(PULL, id=203, merge_commit_sha="b" * 40),
            dict(PULL, id=204, base={"repo": {"id": 99}}),
        ], next_page), ([PULL, PULL], ""),
    ]
    result = sync_history(db, NAME)
    assert result.saved == 1 and result.fixes == [(7, 9, "Fix sample")]
    assert all(call.args[0].startswith("/repos/demo/project") for call in api.call_args_list)
    assert api.call_args_list[-1].args[0].endswith(f"commits/{SHA}/pulls?per_page=100&page=2")
    assert db.execute("SELECT issues_synced_at FROM repositories").fetchone() == (None,)
    assert db.execute("SELECT count(*) FROM pull_requests").fetchone() == (1,)
    api.side_effect = [(REPO, ""), ([ISSUE], "")]
    again = sync_history(db, NAME)
    assert again.cached == 1 and again.fixes == result.fixes


def test_rate_limit_resumes_without_publishing_partial_links(
    db: psycopg.Connection, api: Mock,
) -> None:
    batch = ([ISSUE, dict(ISSUE, id=102, number=8)], "")
    api.side_effect = [
        (REPO, ""), batch, ([dict(EVENT, commit_id=None)], ""), ([EVENT], ""),
        ([PULL], 'rel="next"'), RateLimited(600),
    ]
    with pytest.raises(RateLimited):
        sync_history(db, NAME)
    assert db.execute("SELECT number FROM issues").fetchall() == [(7,)]
    assert db.execute("SELECT count(*) FROM issue_pr_links").fetchone() == (0,)
    api.side_effect = [(REPO, ""), batch, ([EVENT], ""), ([PULL], "")]
    resumed = sync_history(db, NAME)
    assert (resumed.cached, resumed.saved) == (1, 1)
    assert resumed.fixes == [(8, 9, "Fix sample")]


def test_reopening_and_stale_history_cannot_restore_old_fix(
    db: psycopg.Connection, api: Mock,
) -> None:
    api.side_effect = [(REPO, ""), ([ISSUE], ""), ([EVENT], ""), ([PULL], "")]
    sync_history(db, NAME)
    board = Mock()
    reopened = dict(ISSUE, state="open", updated_at="2026-01-04T00:00:00Z")
    board.repository_issues.return_value = (REPO, iter([reopened]))
    board.unlinked_issues.return_value = {}
    sync_issues(db, NAME, client=board)
    api.side_effect = [(REPO, ""), ([ISSUE], ""), ([EVENT], ""), ([PULL], "")]
    assert sync_history(db, NAME).skipped == 1
    assert db.execute("SELECT state, closed_at, history_checked_at FROM issues").fetchone() == (
        "open", None, None,
    )
    assert db.execute("SELECT count(*) FROM issue_pr_links").fetchone() == (0,)


def test_old_closure_and_mentions_do_not_qualify(db: psycopg.Connection, api: Mock) -> None:
    api.side_effect = [(REPO, ""), ([ISSUE], ""), ([
        dict(EVENT, created_at=ISSUE["created_at"]), {"event": "cross-referenced"},
        dict(EVENT, commit_id=None),
    ], "")]
    result = sync_history(db, NAME)
    assert result.saved == 1 and not result.fixes


def test_reject_private_repo_and_invalid_commit(db: psycopg.Connection, api: Mock) -> None:
    api.side_effect = [(dict(REPO, visibility="private"), "")]
    with pytest.raises(GitHubError, match="public"):
        sync_history(db, NAME)
    api.side_effect = [(REPO, ""), ([ISSUE], ""), ([dict(EVENT, commit_id="../other")], "")]
    with pytest.raises(GitHubError, match="commit"):
        sync_history(db, NAME)
    assert db.execute("SELECT count(*) FROM issues").fetchone() == (0,)


def test_changed_revision_invalidates_cache_and_removes_old_link(
    db: psycopg.Connection, api: Mock,
) -> None:
    api.side_effect = [(REPO, ""), ([ISSUE], ""), ([EVENT], ""), ([PULL], "")]
    sync_history(db, NAME)
    changed = dict(ISSUE, updated_at="2026-01-05T00:00:00Z")
    foreign = dict(EVENT, commit_url=f"https://api.github.com/repos/other/project/commits/{SHA}")
    api.side_effect = [(REPO, ""), ([changed], ""), ([foreign], "")]
    result = sync_history(db, NAME)
    assert result.saved == 1 and not result.fixes
    assert db.execute("SELECT count(*) FROM issue_pr_links").fetchone() == (0,)


def test_candidates_include_unlinked_closures_and_only_verified_pulls(
    db: psycopg.Connection, api: Mock,
) -> None:
    batch = [ISSUE, dict(ISSUE, id=102, number=8, title="Discussion")]
    api.side_effect = [
        (REPO, ""), (batch, ""), ([EVENT], ""), ([PULL, dict(PULL, id=202, number=10)], ""),
        ([dict(EVENT, commit_id=None)], ""),
    ]
    sync_history(db, NAME)
    sid = indexing.begin_snapshot(db, 42, NAME, SHA)
    other = indexing.begin_snapshot(db, 43, "demo/other", SHA)
    db.execute("INSERT INTO issue_pr_links (issue_id, pull_request_id) VALUES (102, 201)")
    assert history.candidates(db, other, 50) == []
    linked, discussion = history.candidates(db, sid, 50)
    assert linked.pulls == ((9, "Fix sample"), (10, "Fix sample"))
    assert discussion.number == 8 and not discussion.pulls
    assert history.candidates(db, sid, 7) == [discussion]
    db.execute("UPDATE pull_requests SET merge_commit_sha = %s", ("b" * 40,))
    assert not history.candidates(db, sid, 50)[0].pulls
    db.execute("UPDATE issues SET history_checked_at = NULL WHERE number = 7")
    assert history.candidates(db, sid, 50) == [discussion]
