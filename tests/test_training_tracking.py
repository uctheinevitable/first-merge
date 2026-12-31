"""Sample data for metric projection and optional, local-only SQLite integration."""

from importlib.util import find_spec
from pathlib import Path

import pytest

from ml.train.checkpoint import Progress
from ml.train.dataset import Example, Pilot
from ml.train.tracking import Tracker, history, metrics, read_points


PILOT = Pilot("sample-data", "selection", (Example(1, 0, 0.5, ()), Example(2, 0, 1.0, ())))
IDENTITY = {"mode": "smoke", "config": {"seed": 42}, "total_steps": 2,
            "selection": "selection", "dataset": "sample-data"}
WEIGHTS = (0.5, 1.0)
requires_mlflow = pytest.mark.skipif(find_spec("mlflow") is None, reason="Optional MLflow not installed")


def update(step: int) -> dict:
    return {"step": step, "groups": [0, 1], "loss": 1.5, "learning_rate": 0.01,
            "peak_allocated_bytes": 100, "peak_reserved_bytes": 200, "groups_per_second": 4.0}


def test_normalization_preserves_original_loss() -> None:
    row = update(1)
    points = metrics(row, WEIGHTS)
    assert points["loss", 1] == row["loss"] == 1.5
    assert points["mean_group_weight", 1] == 0.75
    assert points["normalized_loss", 1] == 2.0
    assert len(points) == 7


def test_validation_and_update_share_a_step() -> None:
    progress = Progress(updates=[update(1)])
    progress.validate(0.5, 3)
    points = history(progress, WEIGHTS)
    assert len(points) == 9
    assert points["validation_mrr", 1] == 0.5
    assert points["validation_issues", 1] == 3
    progress.updates.append(update(1))
    with pytest.raises(ValueError, match="Repeated"):
        history(progress, WEIGHTS)


def test_bad_inputs_are_rejected_before_logging() -> None:
    with pytest.raises(ValueError, match="indices"):
        metrics({**update(1), "groups": [-1]}, WEIGHTS)
    with pytest.raises(ValueError, match="metric"):
        metrics({**update(1), "loss": float("nan")}, WEIGHTS)
    with pytest.raises(ValueError, match="pilot"):
        Tracker({**IDENTITY, "selection": "changed"}, Progress(), PILOT)


@requires_mlflow
def test_resume_and_repeated_import_are_idempotent(tmp_path: Path) -> None:
    progress = Progress()
    first = Tracker(IDENTITY, progress, PILOT, tmp_path)
    progress.updates.append(update(1))
    first.log(progress.updates[-1])
    first.finish(progress)
    resumed = Tracker(IDENTITY, progress, PILOT, tmp_path)
    assert resumed.run_id == first.run_id
    progress.updates.append(update(2))
    progress.validate(0.5, 3)
    resumed.log(progress.updates[-1])
    resumed.log(progress.validations[-1])
    resumed.finish(progress)
    again = Tracker(IDENTITY, progress, PILOT, tmp_path)
    assert again.run_id == first.run_id
    assert again.client.get_run(again.run_id).info.status == "FINISHED"
    assert read_points(again.client, again.run_id) == history(progress, WEIGHTS)


@requires_mlflow
def test_live_points_ahead_of_checkpoint_are_isolated(tmp_path: Path) -> None:
    progress = Progress(updates=[update(1)])
    first = Tracker(IDENTITY, progress, PILOT, tmp_path)
    first.log(update(2))
    recovered = Tracker(IDENTITY, progress, PILOT, tmp_path)
    assert recovered.run_id != first.run_id
    assert read_points(recovered.client, recovered.run_id) == history(progress, WEIGHTS)
