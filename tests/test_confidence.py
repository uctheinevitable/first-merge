"""Sample data for validation threshold selection and undefined group rates."""

import pytest

from ml.eval.confidence import Observation, sweep


def test_equal_cutoff_is_accepted_and_fewer_warnings_break_ties() -> None:
    result = sweep([
        Observation(1 / 61, False, True),
        Observation(2 / 110, True, False),
        Observation(2 / 110, False, False),
        Observation(2 / 61, True, True),
    ])
    table = result["thresholds"]
    assert isinstance(table, list)
    assert result["selected_index"] == 1
    assert table[1]["balanced_accuracy"] == table[2]["balanced_accuracy"] == 0.75
    assert table[1]["coverage"] == 0.75
    assert table[1]["accepted"]["first_accuracy"] == pytest.approx(2 / 3)
    assert table[1]["warned"]["first_accuracy"] == 0
    assert table[1]["warned"]["acc_at_5"] == 1
    assert table[0]["warned"]["first_accuracy"] is None


def test_no_separation_retains_baseline() -> None:
    result = sweep([Observation(1 / 61, hit, hit) for hit in (True, False)])
    assert result["selected_index"] == 0
    table = result["thresholds"]
    assert isinstance(table, list) and table[1]["accepted"]["acc_at_5"] is None


def test_one_class_cannot_estimate_balanced_accuracy() -> None:
    result = sweep([Observation(2 / 61, True, False)])
    table = result["thresholds"]
    assert isinstance(table, list) and table[0]["balanced_accuracy"] is None
    assert result["selected_index"] == 0


@pytest.mark.parametrize("score", [float("nan"), float("inf"), -1.0, 0.0, 1.5])
def test_invalid_hybrid_score(score: float) -> None:
    with pytest.raises(ValueError, match="hybrid scores"):
        sweep([Observation(score, False, False)])
