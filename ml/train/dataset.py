"""Load the frozen pilot offline in selection order, before tokenization or shuffling."""

from dataclasses import dataclass
import json
from statistics import fmean
from typing import ClassVar

import duckdb

from ml.data.groups import TrainingGroup
from ml.data.training_analysis import PLAN, GroupIndex, review


@dataclass(frozen=True, slots=True)
class Example:
    """Only pairs enter BGE. Keep provenance and loss supervision separate."""

    position: int
    positive_index: int
    weight: float
    pairs: tuple[tuple[str, str], ...]
    target: ClassVar[int] = TrainingGroup.target


@dataclass(frozen=True, slots=True)
class Pilot:
    """The selection digest also identifies the weighting policy and group order."""

    dataset_sha256: str
    selection_sha256: str
    groups: tuple[Example, ...]

    def summary(self) -> dict[str, str | int | float]:
        """Count pair slots including competitors reused across positives."""
        weights = [group.weight for group in self.groups]
        return {
            "dataset_sha256": self.dataset_sha256,
            "selection_sha256": self.selection_sha256,
            "positions": len({group.position for group in self.groups}),
            "groups": len(self.groups),
            "pair_slots": sum(len(group.pairs) for group in self.groups),
            "min_weight": min(weights),
            "mean_weight": fmean(weights),
            "max_weight": max(weights),
        }


def load_pilot() -> Pilot:
    """Reject stale data or edited selection entries before exposing any examples."""
    saved = PLAN.read_bytes()
    checked: GroupIndex = {}
    report, expected = review(collect=checked)
    if saved != expected:
        raise ValueError(f"Selection differs from the verified pilot. Review Step 8.8: {PLAN}")

    # Offsets refer to the original positives, even when earlier ones were duplicates.
    plan = json.loads(expected)
    groups = []
    for entry in plan["groups"]:
        i, j = entry["position"], entry["positive_index"]
        groups.append(Example(i, j, entry["weight"], checked[i, j].pairs()))
    return Pilot(plan["dataset_sha256"], report["selection_sha256"], tuple(groups))


if __name__ == "__main__":
    try:
        pilot = load_pilot()
        first = pilot.groups[0]
        issue, passage = first.pairs[first.target]
        # Escape repository text so terminal control characters stay inert.
        print(json.dumps({
            **pilot.summary(),
            "first_group": {
                "position": first.position, "positive_index": first.positive_index,
                "target": first.target, "weight": first.weight,
                "issue_preview": issue[:200], "passage_preview": passage[:300],
            },
        }, indent=2, ensure_ascii=True))
    except (KeyError, TypeError, ValueError, OSError, duckdb.Error) as error:
        raise SystemExit(f"Training data check stopped: {error}") from error
