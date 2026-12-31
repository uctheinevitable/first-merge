"""Atomic local snapshots for BGE. Only completed optimizer steps can be resumed."""

from dataclasses import asdict, dataclass, field
import json
from math import isfinite
from pathlib import Path
from tempfile import NamedTemporaryFile

import torch


@dataclass
class Progress:
    """The number of committed updates is also the next zero-based schedule index."""

    updates: list[dict] = field(default_factory=list)
    validations: list[dict] = field(default_factory=list)
    resumes: list[int] = field(default_factory=list)

    @property
    def step(self) -> int:
        return len(self.updates)

    @property
    def best(self) -> dict | None:
        """Resolve equal file MRR in favor of the earlier checkpoint."""
        return max(self.validations, key=lambda row: row["mrr"], default=None)

    @property
    def stopped(self) -> bool:
        """Stop after one full validation without a strict improvement."""
        return bool(self.validations and self.best != self.validations[-1])

    def validate(self, mrr: float, count: int) -> bool:
        """Return whether the latest model should be published as the best one."""
        if not 0 <= mrr <= 1 or count < 1 or self.step < 1:
            raise ValueError("Invalid validation result")
        if self.validations and self.validations[-1]["step"] >= self.step:
            raise ValueError("Validation already recorded for this step")
        self.validations.append({"step": self.step, "mrr": mrr, "issues": count})
        return not self.stopped


def _publish(path: Path, data: dict) -> None:
    """Close the temporary file before replacing a Windows checkpoint."""
    stream = NamedTemporaryFile(dir=path.parent, delete=False)
    temp = Path(stream.name)
    try:
        with stream:
            if path.suffix == ".json":
                stream.write(json.dumps(data, indent=2, allow_nan=False).encode())
            else:
                torch.save(data, stream)
        temp.replace(path)
    finally:
        temp.unlink(missing_ok=True)


def save(
    folder: Path, identity: dict, progress: Progress, model: torch.nn.Module,
    optimizer: torch.optim.Optimizer, *, improved: bool = False,
) -> None:
    """Save recovery state separately from the best model and notebook report."""
    folder.mkdir(parents=True, exist_ok=True)
    report = {"identity": identity, "progress": asdict(progress), "best": progress.best}
    weights = model.state_dict()
    cuda = next(model.parameters()).is_cuda
    if improved:
        _publish(folder / "best.pt", {"identity": identity, "best": progress.best, "model": weights})
    _publish(folder / "latest.pt", {
        **report, "model": weights, "optimizer": optimizer.state_dict(),
        "cpu_rng": torch.get_rng_state(), "cuda_rng": torch.cuda.get_rng_state() if cuda else None,
    })
    _publish(folder / "progress.json", report)


def restore(
    folder: Path, identity: dict, model: torch.nn.Module, optimizer: torch.optim.Optimizer,
) -> Progress:
    """Stage tensors on CPU to avoid a second GPU copy. Restore dropout state last."""
    state = torch.load(folder / "latest.pt", map_location="cpu", weights_only=True)
    if state["identity"] != identity:
        raise ValueError("Checkpoint inputs, settings or hardware changed")
    progress = Progress(**state["progress"])
    if (not 1 <= progress.step <= identity["total_steps"]
            or any(row["step"] != i or not isfinite(row["loss"])
                   for i, row in enumerate(progress.updates, 1))
            or progress.best != state["best"]):
        raise ValueError("Inconsistent checkpoint progress")
    model.load_state_dict(state["model"], strict=True)
    optimizer.load_state_dict(state["optimizer"])
    if not optimizer.state or any(int(s["step"]) != progress.step for s in optimizer.state.values()):
        raise ValueError("AdamW step disagrees with checkpoint progress")
    torch.set_rng_state(state["cpu_rng"])
    if next(model.parameters()).is_cuda:
        torch.cuda.set_rng_state(state["cuda_rng"])
    progress.resumes.append(progress.step)
    return progress
