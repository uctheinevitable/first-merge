"""Sample data for durable manual stages, separate from GitHub issue state."""

import psycopg
import pytest

from database.queries import contributions as tracker
from database.queries import indexing


@pytest.fixture
def pair(db: psycopg.Connection) -> tuple[int, int]:
    """Issue #7 exists independently in two public repositories."""
    first = indexing.begin_snapshot(db, 42, "demo/one", "a" * 40)
    second = indexing.begin_snapshot(db, 43, "demo/two", "b" * 40)
    db.execute("""
        INSERT INTO issues (github_id, repository_id, number, title, state, labels,
                            assignees, created_at, updated_at)
        VALUES (101, 42, 7, 'First', 'open', '{}', '{}', now(), now()),
               (102, 43, 7, 'Second', 'open', '{}', '{}', now(), now())
    """)
    return first, second


def test_distinct_issues_and_manual_corrections(db: psycopg.Connection, pair: tuple[int, int]) -> None:
    first, second = pair
    assert tracker.tracking(db, first, 7) == tracker.Tracking(101, None)
    assert tracker.start(db, 101) == tracker.Tracking(101, 0)
    assert tracker.start(db, 102) == tracker.Tracking(102, 0)
    for stage in (0, 1, 2, 2, 4, 3, 5):
        item = tracker.change(db, 101, stage)
        assert item and item.stage == stage
    assert tracker.start(db, 101) == tracker.Tracking(101, 5)
    assert tracker.tracking(db, second, 7) == tracker.Tracking(102, 0)
    cards = {card.issue_id: card for card in tracker.listing(db)}
    assert [stage for stage, _ in cards[101].history] == [5, 3, 4, 2, 1, 0]
    assert len(cards[102].history) == 1
    assert db.execute("SELECT DISTINCT state FROM issues").fetchall() == [("open",)]
    with pytest.raises(ValueError):
        tracker.change(db, 101, -1)


def test_history_survives_index_removal_and_reimport(
    db: psycopg.Connection, pair: tuple[int, int],
) -> None:
    tracker.start(db, 101)
    db.execute("DELETE FROM repositories WHERE github_id = 42")
    item = tracker.change(db, 101, 2)
    assert item and item.state is None and item.repository == "demo/one"
    assert item.title == "First" and len(item.history) == 2
    sid = indexing.begin_snapshot(db, 42, "demo/renamed", "c" * 40)
    db.execute("""
        INSERT INTO issues (github_id, repository_id, number, title, state, labels,
                            assignees, created_at, updated_at)
        VALUES (101, 42, 7, 'New title', 'open', '{}', '{}', now(), now())
    """)
    assert tracker.tracking(db, sid, 7) == tracker.Tracking(101, 2)
    restored, = tracker.listing(db)
    assert restored.repository == "demo/renamed" and restored.title == "New title"


def test_history_failure_rolls_back_stage(db: psycopg.Connection, pair: tuple[int, int]) -> None:
    """Force a write error in the temporary schema to verify atomicity."""
    tracker.start(db, 101)
    db.execute("ALTER TABLE contribution_history ADD CHECK (stage <> 3)")
    with pytest.raises(psycopg.errors.CheckViolation):
        tracker.change(db, 101, 3)
    item, = tracker.listing(db)
    assert item.stage == 0 and len(item.history) == 1
