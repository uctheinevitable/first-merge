"""Sample data for a single issue. No PostgreSQL, model weights or GPU required."""

from unittest.mock import MagicMock, Mock
from uuid import UUID

import pytest

from backend.brief.search import Search
from backend.retrieve.bm25 import Match
from backend.retrieve.reranker import ScoredPair
from database.queries.retrieval import Issue, Location
from ml.eval import rerank_issue as pilot


@pytest.fixture
def result(monkeypatch: pytest.MonkeyPatch) -> Search:
    issue = Issue("demo/project", "a" * 40, 7, "parse", "config")
    chunks = [
        Match(UUID(int=i), 1 / i, Location("app.py", None, i, i), f"value = {i}")
        for i in range(1, 52)
    ]
    doc = Match(UUID(int=52), 1, Location("README.md", None, 1, 1), "Help")
    found = Search(
        issue=issue, candidates=chunks, docs=[doc], reasons={},
        method="Hybrid", notice="", omitted=0, tests=[], runner=None,
    )
    monkeypatch.setattr(pilot, "connect", MagicMock())
    monkeypatch.setattr(pilot, "search", Mock(return_value=found))
    return found


def test_rank_changes_keep_source_windows(
    result: Search, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str],
) -> None:
    load = Mock()
    monkeypatch.setattr(pilot.Reranker, "load", load)
    load.return_value.rank.return_value = [
        ScoredPair(i, float(i), 0, 3) for i in range(50, 0, -1)
    ]
    rows = pilot.inspect_issue(1, 7)
    load.assert_called_once_with(offline=True)
    load.return_value.rank.assert_called_once_with(
        "parse\nconfig", [f"app.py\nvalue = {i}" for i in range(1, 51)],
    )
    assert [row.match for row in rows] == result.candidates[:50][::-1]
    assert rows[0].rank == 1 and rows[0].pair.input_rank == 50
    assert "L50-L50" in capsys.readouterr().out


def test_fallback_stops_before_model_load(result: Search, monkeypatch: pytest.MonkeyPatch) -> None:
    from dataclasses import replace

    fallback = replace(result, method="BM25", notice="Semantic search unavailable")
    monkeypatch.setattr(pilot, "search", Mock(return_value=fallback))
    load = Mock()
    monkeypatch.setattr(pilot.Reranker, "load", load)
    with pytest.raises(ValueError, match="Semantic search unavailable"):
        pilot.inspect_issue(1, 7)
    load.assert_not_called()


def test_duplicate_input_rank_cannot_reuse_a_citation(result: Search) -> None:
    model = Mock()
    model.rank.return_value = [ScoredPair(1, 0.0, 0, 0)] * 2
    with pytest.raises(ValueError, match="exactly once"):
        pilot.compare(result.issue.text, result.candidates[:2], model)
