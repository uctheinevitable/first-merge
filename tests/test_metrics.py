"""Sample data with hand-calculated expectations for file-level scoring."""

import pytest

from ml.eval.metrics import score_issue, summarize


def test_best_chunk_per_file_and_duplicate_labels() -> None:
    paths = ["x", "x", "a", "y", "z", "b"]
    row = score_issue(["a", "b", "a"], paths, candidate_chunks=paths, latency_ms=7)
    assert row is not None
    assert (row.target_count, row.hits_at_5, row.first_rank) == (2, 2, 2)
    result = summarize([row])
    assert result.acc_at_5 == result.recall_at_5 == 1
    assert result.mrr == 0.5
    assert result.p50_ms == result.p95_ms == 7


def test_candidate_cutoff_before_deduplication_and_reranking() -> None:
    original = ["x"] * 49 + ["a", "b"]
    row = score_issue(["a", "b"], ["a"], candidate_chunks=iter(original), latency_ms=0)
    assert row is not None and row.candidate_hits_at_50 == 1
    assert summarize([row]).candidate_recall_at_50 == 0.5


def test_candidates_are_measured_before_reranking() -> None:
    row = score_issue(["a"], ["x"], candidate_chunks=["a", "x"], latency_ms=2)
    result = summarize([row])
    assert result.candidate_recall_at_50 == 1
    assert result.recall_at_5 == result.mrr == 0


def test_first_hit_beyond_five_counts_for_mrr() -> None:
    paths = ["a", "b", "c", "d", "e", "f"]
    row = score_issue(["f"], paths, candidate_chunks=paths, latency_ms=1)
    assert row is not None and row.hits_at_5 == 0
    assert row.reciprocal_rank == pytest.approx(1 / 6)


def test_large_patches_remain_in_denominator() -> None:
    paths = ["a", "b", "c", "d", "e", "f"]
    row = score_issue(paths, paths, candidate_chunks=paths, latency_ms=1)
    result = summarize([row])
    assert result.over_five_targets == 1
    assert result.acc_at_5 == 0
    assert result.recall_at_5 == pytest.approx(5 / 6)


def test_no_targets_and_empty_predictions_are_distinct() -> None:
    excluded = score_issue([], [], candidate_chunks=[], latency_ms=100)
    miss = score_issue(["a"], [], candidate_chunks=[], latency_ms=0)
    assert excluded is None
    result = summarize([excluded, miss])
    assert (result.total, result.scored, result.no_target) == (2, 1, 1)
    assert result.mrr == result.acc_at_5 == result.recall_at_5 == result.p95_ms == 0


def test_no_scorable_issues_has_no_measured_values() -> None:
    result = summarize([None])
    assert result.no_target == 1
    assert result.acc_at_5 is result.mrr is result.recall_at_5 is None
    assert result.candidate_recall_at_50 is result.p50_ms is result.p95_ms is None


def test_issue_weighting_and_interpolated_latency() -> None:
    first = score_issue(["a", "b"], ["a"], candidate_chunks=["a"], latency_ms=30)
    second = score_issue(["x"], ["y", "x"], candidate_chunks=["y", "x"], latency_ms=10)
    result = summarize([first, second])
    assert result.acc_at_5 == 0.5
    assert result.recall_at_5 == result.mrr == result.candidate_recall_at_50 == 0.75
    assert result.p50_ms == 20
    assert result.p95_ms == 29


@pytest.mark.parametrize("invalid", [-1, float("inf"), float("nan")])
def test_invalid_latency(invalid: float) -> None:
    with pytest.raises(ValueError, match="Latency"):
        score_issue(["a"], [], candidate_chunks=[], latency_ms=invalid)
