"""Plan optimizer updates and score one complete BGE group without loading weights."""

from dataclasses import asdict, dataclass
import json
from math import ceil, isfinite

import duckdb
import torch
from torch.nn import functional as F

from backend.retrieve.reranker import MAX_TOKENS, MODEL, REVISION
from ml.train.dataset import Example, load_pilot
from ml.train.token_cache import WIDTH


@dataclass(frozen=True, slots=True)
class TrainingConfig:
    """Starting settings for the GPU probe. Hardware choices are requests until measured."""

    accumulation: int = 8
    epochs: int = 3
    learning_rate: float = 2e-5
    weight_decay: float = 0.01
    warmup_fraction: float = 0.10
    workers: int = 4
    pin_memory: bool = True
    freeze_word_embeddings: bool = True
    prefer_bf16: bool = True
    allow_tf32: bool = True
    fused_adamw: bool = True
    gradient_checkpointing: bool = False
    seed: int = 42

    def __post_init__(self) -> None:
        counts = (self.accumulation, self.epochs, self.workers, self.seed)
        if any(type(value) is not int for value in counts):
            raise ValueError("Counts and seed must be integers")
        if self.accumulation < 1 or not 1 <= self.epochs <= 3 or self.workers < 0:
            raise ValueError("Invalid accumulation, epoch or worker count")
        if not isfinite(self.learning_rate) or self.learning_rate <= 0:
            raise ValueError("Learning rate must be finite and positive")
        if not isfinite(self.weight_decay) or self.weight_decay < 0:
            raise ValueError("Weight decay must be finite and nonnegative")
        if not 0 <= self.warmup_fraction < 1:
            raise ValueError("Warmup fraction must be in [0, 1)")

    def updates(self, groups: int) -> tuple[range, ...]:
        """Index the shuffled order, keeping the final short update in every epoch."""
        if type(groups) is not int or groups < 1:
            raise ValueError("Expected a positive group count")
        return tuple(
            range(start, min(start + self.accumulation, groups))
            for start in range(0, groups, self.accumulation)
        )

    def plan(self, groups: int) -> dict[str, int]:
        """Count optimizer steps before early stopping. Round warmup up to a whole step."""
        windows = self.updates(groups)
        total = len(windows) * self.epochs
        return {
            "groups_per_epoch": groups,
            "pairs_per_group": WIDTH,
            "pairs_per_full_update": WIDTH * self.accumulation,
            "updates_per_epoch": len(windows),
            "last_update_groups": len(windows[-1]),
            "max_updates": total,
            "warmup_updates": ceil(total * self.warmup_fraction),
        }


def group_loss(logits: torch.Tensor, *, weight: float, update_size: int) -> torch.Tensor:
    """Return one group's contribution to the update mean, ready for backward().

    Pass the actual number of groups in this update, including a short final
    window. Do not divide again after accumulation. BGE emits one raw score per
    pair, and the positive always occupies the first slot.
    """
    if logits.shape not in ((WIDTH,), (WIDTH, 1)) or not logits.is_floating_point():
        raise ValueError(f"Expected {WIDTH} floating-point logits for one group")
    if not isfinite(weight) or weight <= 0:
        raise ValueError("Expected a finite positive group weight")
    if type(update_size) is not int or update_size < 1:
        raise ValueError("Expected a positive integer update size")

    # Keep the softmax reduction in FP32 even when the classifier runs in BF16.
    scores = logits.reshape(1, WIDTH).float()
    target = torch.full((1,), Example.target, dtype=torch.long, device=scores.device)
    loss = F.cross_entropy(scores, target) * (weight / update_size)
    if not (torch.isfinite(scores).all() & torch.isfinite(loss)):
        raise ValueError("Non-finite logits or group loss")
    return loss


def sample_scores() -> dict[str, dict[str, float | list[float]]]:
    """Sample data for checking the loss direction. No model inference is involved."""
    result = {}
    for name, margin in (("tied", 0.0), ("positive_first", 2.0), ("positive_last", -2.0)):
        scores = torch.zeros(WIDTH)
        scores[Example.target] = margin
        result[name] = {
            "logits": scores.tolist(),
            "probabilities": scores.softmax(dim=0).tolist(),
            "loss": group_loss(scores, weight=1.0, update_size=1).item(),
            "weight_2_update_8": group_loss(scores, weight=2.0, update_size=8).item(),
        }
    return result


if __name__ == "__main__":
    try:
        pilot = load_pilot()
        config = TrainingConfig()
        print(json.dumps({
            "model": MODEL, "revision": REVISION, "max_tokens": MAX_TOKENS,
            "selection_sha256": pilot.selection_sha256,
            "config": asdict(config), "plan": config.plan(len(pilot.groups)),
            "Sample data": sample_scores(),
        }, indent=2))
    except (OSError, ValueError, KeyError, TypeError, duckdb.Error) as error:
        raise SystemExit(f"Training objective check stopped: {error}") from error
