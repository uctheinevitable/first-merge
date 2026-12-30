"""Sample data for paired file metrics on a frozen chunk shortlist."""

import json
from uuid import UUID

import pytest

from backend.retrieve.bm25 import Match
from backend.retrieve.reranker import ScoredPair
from database.queries.retrieval import Location
from ml.eval.rerank_issue import Movement
from ml.eval.rerank_pilot import evaluate


def test_promoted_file_cannot_recover_missing_target() -> None:
    # Two windows in a.py occupy two candidate slots but one displayed file.
    paths = ["a.py", "a.py", "b.py", "c.py", "d.py", "e.py", "fix.py"]
    rows = []
    for rank, old in enumerate([7, 1, 2, 3, 4, 5, 6], 1):
        loc = Location(paths[old - 1], None, old, old)
        match = Match(UUID(int=old), 1 / old, loc, "source excluded from report")
        rows.append(Movement(rank, ScoredPair(old, 1 / rank, 2, 3), match))

    report = evaluate({"fix.py", "absent.py"}, rows, 10, 20)
    before, after = report["hybrid"], report["reranked"]
    assert isinstance(before, dict) and isinstance(after, dict)
    assert before["top_files"] == ["a.py", "b.py", "c.py", "d.py", "e.py"]
    assert before["reciprocal_rank"] == pytest.approx(1 / 6)
    assert after["reciprocal_rank"] == 1
    assert before["recall_at_5"] == 0 and after["recall_at_5"] == 0.5
    assert not after["all_targets_at_5"]
    assert before["candidate_recall_at_50"] == after["candidate_recall_at_50"] == 0.5
    assert before["latency_ms"] == 10 and after["latency_ms"] == 30
    assert "source excluded" not in json.dumps(report)


def test_empty_shortlist_is_not_a_successful_pilot() -> None:
    with pytest.raises(ValueError, match="shortlist"):
        evaluate({"fix.py"}, [], 10, 0)
