"""Sample data for epoch aggregation, recovery boundaries and checkpoint selection."""

from pathlib import Path

import pytest
import torch

from ml.train.checkpoint import Progress
from ml.train.engine import epoch_order, learning_rate
from ml.train.objective import TrainingConfig
from ml.train.pilot_report import check_best, summarize_epoch, summarize_run
from ml.train.vram_probe import LIMIT_BYTES


CONFIG = TrainingConfig(accumulation=2)


def sample(*scores: float) -> Progress:
    """Three groups make one full update and one half-sized update each epoch."""
    progress = Progress()
    plan = CONFIG.plan(3)
    for epoch, score in enumerate(scores):
        order = epoch_order(3, CONFIG.seed, epoch)
        for window in CONFIG.updates(3):
            step = progress.step + 1
            progress.updates.append({
                "step": step, "groups": [order[i] for i in window],
                "learning_rate": learning_rate(CONFIG, plan, step),
                "loss": 1.0 if len(window) == 2 else 4.0,
                "groups_per_second": float(len(window)),
                "peak_allocated_bytes": 100, "peak_reserved_bytes": 200,
            })
        progress.validate(score, 5)
    return progress


def test_group_weighted_loss_and_elapsed_rate() -> None:
    progress = sample(0.5)
    progress.updates[-1]["peak_reserved_bytes"] = LIMIT_BYTES
    row = summarize_epoch(progress.updates)
    assert row["weighted_loss"] == 2.0
    assert row["update_seconds"] == 2.0 and row["groups_per_second"] == 1.5
    assert not row["within_budget"]


def test_completed_run_can_keep_an_earlier_checkpoint() -> None:
    report = summarize_run(sample(0.4, 0.6, 0.5), CONFIG, 3, 5)
    assert report["status"] == "completed"
    assert report["best"] == {"step": 4, "mrr": 0.6, "issues": 5}
    assert len(report["epochs"]) == 3


def test_tie_stops_at_second_epoch() -> None:
    report = summarize_run(sample(0.4, 0.4), CONFIG, 3, 5)
    assert report["status"] == "early_stopped"
    assert report["best"]["step"] == 2


def test_resume_boundaries_are_not_complete_runs() -> None:
    progress = sample(0.5)
    assert summarize_run(progress, CONFIG, 3, 5)["status"] == "between_epochs"
    progress.validations.clear()
    pending = summarize_run(progress, CONFIG, 3, 5)
    assert pending["status"] == "awaiting_validation" and pending["best"] is None
    progress.updates.pop()
    assert summarize_run(progress, CONFIG, 3, 5)["status"] == "partial_epoch"


def test_reject_inconsistent_validation() -> None:
    with pytest.raises(ValueError, match="coverage"):
        summarize_run(sample(0.5), CONFIG, 3, 6)
    with pytest.raises(ValueError, match="early stopping"):
        summarize_run(sample(0.5, 0.4, 0.6), CONFIG, 3, 5)


def test_checkpoint_must_match_best_step_and_identity(tmp_path: Path) -> None:
    path = tmp_path / "best.pt"
    identity = {"mode": "pilot"}
    best = sample(0.5).best
    torch.save({"identity": identity, "best": best, "model": {"a": torch.ones(1)}}, path)
    check_best(path, identity, best)
    with pytest.raises(ValueError, match="checkpoint"):
        check_best(path, identity, {**best, "step": 4})
    with pytest.raises(ValueError, match="checkpoint"):
        check_best(path, {"mode": "smoke"}, best)
