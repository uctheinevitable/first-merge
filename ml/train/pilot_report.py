"""Audit the saved pilot after training without rerunning inference or using CUDA."""

from hashlib import sha256
import json
from math import fsum, isfinite
from pathlib import Path

import duckdb
import torch

from backend.retrieve.reranker import MODEL, REVISION
from ml.train.checkpoint import Progress
from ml.train.dataset import load_pilot
from ml.train.fit import RUNS, verify_history
from ml.train.objective import TrainingConfig
from ml.train.validation_cache import DIRECTORY, RUN
from ml.train.vram_probe import LIMIT_BYTES


def summarize_epoch(rows: list[dict]) -> dict:
    """Weight update means by actual group counts, including the short last update.

    Recover elapsed update time from recorded rates. This excludes validation,
    checkpoint writes, MLflow logging and time between training processes.
    """
    if not rows:
        raise ValueError("No updates to summarize")
    for row in rows:
        if (not row["groups"] or not isfinite(row["loss"]) or row["loss"] < 0
                or not isfinite(row["groups_per_second"]) or row["groups_per_second"] <= 0
                or not 0 < row["peak_allocated_bytes"] <= row["peak_reserved_bytes"]):
            raise ValueError("Invalid update measurements")
    groups = sum(len(row["groups"]) for row in rows)
    seconds = fsum(len(row["groups"]) / row["groups_per_second"] for row in rows)
    reserved = max(row["peak_reserved_bytes"] for row in rows)
    return {
        "end_step": rows[-1]["step"], "groups": groups,
        "weighted_loss": fsum(row["loss"] * len(row["groups"]) for row in rows) / groups,
        "update_seconds": seconds, "groups_per_second": groups / seconds,
        "peak_allocated_bytes": max(row["peak_allocated_bytes"] for row in rows),
        "peak_reserved_bytes": reserved, "within_budget": reserved < LIMIT_BYTES,
    }


def summarize_run(
    progress: Progress, config: TrainingConfig, groups: int, issues: int,
) -> dict:
    """Audit only committed progress. A saved epoch boundary can await validation."""
    plan = config.plan(groups)
    total = plan["max_updates"]
    width = plan["updates_per_epoch"]
    if not 1 <= progress.step <= total or any(
        row["step"] != i for i, row in enumerate(progress.updates, 1)
    ):
        raise ValueError("Invalid pilot update sequence")
    verify_history(progress, config, groups, total)
    epochs = []
    previous = None
    for number, result in enumerate(progress.validations, 1):
        step = result["step"]
        if issues < 1 or result["issues"] != issues or not 0 <= result["mrr"] <= 1:
            raise ValueError("Invalid validation coverage or MRR")
        if previous is not None and result["mrr"] <= previous and step < progress.step:
            raise ValueError("Training continued past the early stopping boundary")
        previous = result["mrr"]
        stats = summarize_epoch(progress.updates[step - width:step])
        epochs.append({"epoch": number, **stats, "validation_mrr": previous})

    remaining = progress.step - len(epochs) * width
    if remaining:
        status = "awaiting_validation" if remaining == width else "partial_epoch"
    elif progress.step == total:
        status = "completed"
    elif progress.stopped:
        status = "early_stopped"
    else:
        status = "between_epochs"
    return {
        "status": status, "updates": progress.step, "max_updates": total,
        "resumed_from": progress.resumes, "epochs": epochs,
        "unvalidated_updates": remaining, "best": progress.best,
    }


def check_best(path: Path, identity: dict, best: dict) -> None:
    """Inspect local checkpoint metadata without copying a second model to the GPU."""
    state = torch.load(path, weights_only=True, map_location="cpu", mmap=True)
    if (state["identity"] != identity or state["best"] != best
            or not state["model"] or not all(torch.is_tensor(t) for t in state["model"].values())):
        raise ValueError("Best checkpoint disagrees with the pilot report")


def review() -> dict:
    """Bind the saved report to the verified pilot and frozen Run 8 validation manifest."""
    folder = RUNS / "pilot"
    report = json.loads((folder / "progress.json").read_bytes())
    identity = report["identity"]
    pilot = load_pilot()
    manifest = (DIRECTORY / "manifest.json").read_bytes()
    validation = json.loads(manifest)
    config = TrainingConfig(**identity["config"])
    groups = len(pilot.groups)
    if (identity["mode"] != "pilot" or identity["model"] != MODEL or identity["revision"] != REVISION
            or identity["dataset"] != pilot.dataset_sha256 or identity["selection"] != pilot.selection_sha256
            or identity["validation"] != sha256(manifest).hexdigest() or validation["run"] != RUN
            or identity["total_steps"] != config.plan(groups)["max_updates"]):
        raise ValueError("Pilot inputs or schedule differ from the saved run")
    issues = sum(value != "no_target" for _, value in validation["entries"])
    progress = Progress(**report["progress"])
    summary = summarize_run(progress, config, groups, issues)
    if report["best"] != progress.best:
        raise ValueError("Reported best step differs from validation history")
    if progress.best is not None:
        check_best(folder / "best.pt", identity, progress.best)
    return summary


if __name__ == "__main__":
    try:
        print(json.dumps(review(), indent=2, allow_nan=False))
    except (KeyError, TypeError, ValueError, RuntimeError, OSError, duckdb.Error) as error:
        raise SystemExit(f"Pilot review stopped: {error}") from error
