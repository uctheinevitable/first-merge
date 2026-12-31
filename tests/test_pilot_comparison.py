"""Sample data for paired reranker evaluation without GPU, downloads or PostgreSQL."""

from dataclasses import replace
from uuid import UUID

import pytest

from backend.retrieve.reranker import ScoredPair
from database.queries.evaluation import Prediction
from ml.data.split import Instance
from ml.eval.chunking import Evidence
from ml.eval.metrics import IssueScore
from ml.eval.pilot_analysis import Replay, analyze
from ml.train.validation_cache import Shortlist, ValidationIssue


def issue(key: str, target: str) -> ValidationIssue:
    """The duplicate first file occupies two chunk slots but one file rank."""
    paths = ("a.py", "a.py", "b.py", "c.py", "d.py", "e.py", "fix.py")
    predictions = tuple(Prediction(UUID(int=i), path, i, i, 1 / i)
                        for i, path in enumerate(paths, 1))
    ranking = Shortlist(Instance("sample/repo", key, "a" * 40), "Sample data", (target,), 10, predictions)
    return ValidationIssue(ranking, tuple(f"{p}\nSample data" for p in paths))


def replay(*ranks: int) -> Replay:
    return Replay(tuple(ScoredPair(rank, -float(i), 0, int(rank == 7))
                        for i, rank in enumerate(ranks)), 5.0)


ORIGINAL = replay(1, 2, 3, 4, 5, 6, 7)
PROMOTED = replay(7, 1, 2, 3, 4, 5, 6)
ROW = Evidence(IssueScore(1, 0, 1, 6, 15), 1.0, None, 7, 0, 0)


def test_gain_and_retrieval_miss_remain_paired() -> None:
    issues = (issue("gain", "fix.py"), issue("miss", "absent.py"))
    evidence = {"gain": ROW, "miss": replace(ROW, score=IssueScore(1, 0, 0, None, 15))}
    base = {"miss": ORIGINAL, "gain": ORIGINAL}
    tuned = {"gain": PROMOTED, "miss": PROMOTED}
    result = analyze(issues, evidence, base, tuned, draws=20)
    metrics = result["metrics"]
    assert {row["candidate_recall_at_50"] for row in metrics.values()} == {0.5}
    assert metrics["hybrid"]["mrr"] == pytest.approx(1 / 12)
    assert metrics["tuned"]["mrr"] == metrics["tuned"]["acc_at_5"] == 0.5
    assert metrics["tuned"]["p50_ms"] == 15
    comparison = result["comparisons"]["tuned_minus_pretrained"]
    assert comparison["transitions"] == {"kept": 0, "gained": 1, "lost": 0, "missed_both": 1}
    assert comparison["intervals_95"]["candidate_recall_at_50"] == [0.0, 0.0]
    assert result["tuned_miss_flags"]["missing_target"] == 1
    assert result["issues"]["gain"]["observations"]["target_code_trimmed"]
    assert result["tuned_miss_flags"]["target_code_trimmed"] == 0
    assert result == analyze(issues, evidence, base, tuned, draws=20)


def test_demotion_and_negative_difference() -> None:
    result = analyze((issue("x", "e.py"),), {"x": ROW}, {"x": ORIGINAL}, {"x": PROMOTED}, draws=5)
    change = result["issues"]["x"]["changes"]["tuned_minus_hybrid"]
    assert change["transition"] == "lost" and change["demoted"] == ["e.py"]
    assert result["comparisons"]["tuned_minus_hybrid"]["delta"]["acc_at_5"] == -1.0
    assert result["tuned_miss_flags"]["target_below_five"] == 1


@pytest.mark.parametrize("bad", [
    replay(1, 1, 3, 4, 5, 6, 7), replay(1, 2), replace(ORIGINAL, milliseconds=float("nan")),
])
def test_reject_damaged_replay(bad: Replay) -> None:
    with pytest.raises(ValueError, match="Invalid reranker"):
        bad.order(7)


def test_reject_changed_issue_set_and_truncation() -> None:
    items = (issue("x", "fix.py"),)
    with pytest.raises(ValueError, match="Unpaired"):
        analyze(items, {"x": ROW}, {"x": ORIGINAL}, {"y": PROMOTED})
    changed = replace(PROMOTED, pairs=(replace(PROMOTED.pairs[0], code_omitted=3), *PROMOTED.pairs[1:]))
    with pytest.raises(ValueError, match="token budgets"):
        analyze(items, {"x": ROW}, {"x": ORIGINAL}, {"x": changed})
    with pytest.raises(ValueError, match="coverage"):
        analyze((issue("x", "absent.py"),), {"x": ROW}, {"x": ORIGINAL}, {"x": PROMOTED})
