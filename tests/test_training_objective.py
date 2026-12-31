"""Sample data for the training objective. All gradient checks run on CPU."""

from math import log

import pytest
import torch

from ml.train.objective import TrainingConfig, group_loss, sample_scores


def test_pilot_schedule_preserves_every_group() -> None:
    config = TrainingConfig()
    windows = config.updates(2076)
    assert [i for window in windows for i in window] == list(range(2076))
    assert config.plan(2076) == {
        "groups_per_epoch": 2076, "pairs_per_group": 8, "pairs_per_full_update": 64,
        "updates_per_epoch": 260, "last_update_groups": 4,
        "max_updates": 780, "warmup_updates": 78,
    }
    assert config.updates(8) == (range(8),)
    assert config.updates(1) == (range(1),)
    with pytest.raises(ValueError):
        config.updates(0)


def test_sample_direction_and_scaling() -> None:
    samples = sample_scores()
    tied = samples["tied"]
    assert tied["probabilities"] == [0.125] * 8
    assert tied["loss"] == pytest.approx(log(8))
    assert tied["weight_2_update_8"] == pytest.approx(log(8) / 4)
    assert samples["positive_first"]["loss"] < tied["loss"] < samples["positive_last"]["loss"]


def test_accumulation_matches_joint_gradient_in_both_windows() -> None:
    """Unequal weights must survive even when their sum differs from the group count."""
    scores = torch.linspace(-2, 2, 12 * 8).reshape(12, 8).requires_grad_()
    weights = torch.tensor([0.25, 1.0, 3.0] * 4)
    for window in TrainingConfig().updates(12):
        scores.grad = None
        for i in window:
            group_loss(scores[i, :, None], weight=weights[i].item(), update_size=len(window)).backward()

        block = slice(window.start, window.stop)
        reference = scores.detach()[block].clone().requires_grad_()
        correct = reference.softmax(dim=1)[:, 0]
        expected = -(correct.log() * weights[block]).mean()
        expected.backward()
        torch.testing.assert_close(scores.grad[block], reference.grad)


def test_bf16_large_scores_keep_finite_gradients() -> None:
    scores = torch.tensor([-1000.0] + [1000.0] * 7, dtype=torch.bfloat16, requires_grad=True)
    loss = group_loss(scores, weight=1.0, update_size=1)
    assert loss.dtype == torch.float32 and torch.isfinite(loss)
    loss.backward()
    assert scores.grad[0] < 0 and (scores.grad[1:] > 0).all()


@pytest.mark.parametrize("scores", [
    torch.zeros(7), torch.zeros(2, 8), torch.zeros(8, dtype=torch.long),
    torch.tensor([0.0] * 7 + [float("-inf")]), torch.full((8,), float("nan")),
])
def test_invalid_logits(scores: torch.Tensor) -> None:
    with pytest.raises(ValueError, match="logits"):
        group_loss(scores, weight=1.0, update_size=1)


@pytest.mark.parametrize("weight,size", [(0.0, 1), (-1.0, 1), (float("nan"), 8), (1.0, 0)])
def test_invalid_scaling(weight: float, size: int) -> None:
    with pytest.raises(ValueError):
        group_loss(torch.zeros(8), weight=weight, update_size=size)


@pytest.mark.parametrize("settings", [
    {"accumulation": 0}, {"epochs": 4}, {"workers": -1}, {"learning_rate": float("inf")},
    {"weight_decay": -0.1}, {"warmup_fraction": 1.0},
])
def test_invalid_config(settings: dict[str, int | float]) -> None:
    with pytest.raises(ValueError):
        TrainingConfig(**settings)
