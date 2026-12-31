"""Run a short recovery check or the full pilot from a fresh PowerShell process."""

import argparse
from contextlib import closing
from dataclasses import asdict
import json
from pathlib import Path

import duckdb
import psycopg
import torch
import transformers

from backend.ingest.github import GitHubError
from backend.retrieve.reranker import MODEL, REVISION, Reranker, load_tokenizer
from ml.data.training_store import ROOT
from ml.train.checkpoint import Progress, restore, save
from ml.train.dataset import Pilot, load_pilot
from ml.train.engine import batches, epoch_order, learning_rate, update, validation_mrr
from ml.train.objective import TrainingConfig
from ml.train.runtime import optimizer_for, training_model
from ml.train.token_cache import TokenCache, open_cache
from ml.train.tracking import Tracker
from ml.train.validation_cache import ValidationIssue, load_validation


RUNS = ROOT.parent / "runs"
SAVE_EVERY = 50


def verify_history(progress: Progress, config: TrainingConfig, groups: int, total: int) -> None:
    """Reject skipped groups or skipped validations before resuming a shuffled epoch."""
    windows = config.updates(groups)
    plan = config.plan(groups)
    boundaries = []
    for epoch in range(config.epochs):
        start = epoch * len(windows)
        if start >= progress.step:
            break
        order = epoch_order(groups, config.seed, epoch)
        for offset, row in enumerate(progress.updates[start:start + len(windows)]):
            expected = [order[i] for i in windows[offset]]
            if (row["groups"] != expected
                    or row["learning_rate"] != learning_rate(config, plan, start + offset + 1)):
                raise ValueError("Saved group order or learning rate differs from the schedule")
        end = min(start + len(windows), total)
        if end <= progress.step:
            boundaries.append(end)
    recorded = [row["step"] for row in progress.validations]
    # Recovery may have been saved just before the last validation started.
    if recorded != boundaries and boundaries != [*recorded, progress.step]:
        raise ValueError("Missing or unexpected validation checkpoint")


def fit(
    folder: Path, identity: dict, progress: Progress, config: TrainingConfig,
    ranker: Reranker, optimizer: torch.optim.Optimizer, pilot: Pilot, cache: TokenCache,
    issues: tuple[ValidationIssue, ...], limit: int | None, tracker: Tracker | None = None,
) -> None:
    """Advance from a committed step. A boundary checkpoint may still need validation."""
    model = ranker.model
    plan = config.plan(len(pilot.groups))
    windows = config.updates(len(pilot.groups))
    total = identity["total_steps"]
    verify_history(progress, config, len(pilot.groups), total)
    stop = min(total, progress.step + limit) if limit is not None else total
    bf16 = identity["bf16"]
    for epoch in range(config.epochs):
        start = epoch * len(windows)
        end = min(start + len(windows), total)
        if start >= total or progress.stopped:
            break
        if progress.step > end or (progress.validations and progress.validations[-1]["step"] >= end):
            continue
        if progress.step < min(end, stop):
            model.train()
            order = epoch_order(len(pilot.groups), config.seed, epoch)
            remaining = windows[progress.step - start:min(end, stop) - start]
            indices = (order[i] for window in remaining for i in window)
            with closing(batches(cache, indices, model.config.pad_token_id, config)) as stream:
                for window in remaining:
                    step = progress.step + 1
                    row = update(
                        model, optimizer, pilot, stream, len(window), step=step,
                        lr=learning_rate(config, plan, step), bf16=bf16,
                    )
                    progress.updates.append(row)
                    print(json.dumps(row, allow_nan=False), flush=True)
                    if step % SAVE_EVERY == 0 or step in (stop, end):
                        save(folder, identity, progress, model, optimizer)
                        print(f"Saved update {step}", flush=True)
                    if tracker is not None:
                        try:
                            tracker.log(row)
                        except Exception:
                            # Preserve even an unscheduled update if the local store fails.
                            save(folder, identity, progress, model, optimizer)
                            raise
        if progress.step == end:
            optimizer.zero_grad(set_to_none=True)
            print(f"Validating {len(issues)} issues at update {end}", flush=True)
            mrr = validation_mrr(ranker, issues, bf16=bf16)
            improved = progress.validate(mrr, len(issues))
            save(folder, identity, progress, model, optimizer, improved=improved)
            if tracker is not None:
                tracker.log(progress.validations[-1])
            print(json.dumps({"validation": progress.validations[-1], "best": progress.best,
                              "early_stop": progress.stopped}), flush=True)
        if progress.step >= stop:
            break
    if tracker is not None:
        tracker.finish(progress)


def run(mode: str, resume: bool, limit: int | None, *, track: bool = False) -> None:
    """Keep smoke weights separate. Both modes use the full pilot learning-rate schedule."""
    folder = RUNS / mode
    latest = folder / "latest.pt"
    if resume and not latest.is_file():
        raise ValueError("No recovery checkpoint found for this run")
    if not resume and folder.exists() and any(folder.iterdir()):
        raise ValueError("Run already exists. Use --resume to continue it.")
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required. No CPU training fallback.")
    config = TrainingConfig()
    pilot = load_pilot()
    issues, validation = load_validation()
    plan = config.plan(len(pilot.groups))
    with open_cache(pilot) as cache:
        identity = {
            "version": 1, "mode": mode, "config": asdict(config), "model": MODEL,
            "revision": REVISION, "dataset": pilot.dataset_sha256, "selection": pilot.selection_sha256,
            "tokens": cache.path.name, "validation": validation["validation_sha256"],
            "total_steps": 4 if mode == "smoke" else plan["max_updates"],
            "gpu": torch.cuda.get_device_name(), "cuda": torch.version.cuda,
            "torch": str(torch.__version__), "transformers": transformers.__version__,
            "bf16": config.prefer_bf16 and torch.cuda.is_bf16_supported(),
        }
        tokenizer = load_tokenizer()
        model = training_model(config)
        optimizer = optimizer_for(model, config)
        progress = restore(folder, identity, model, optimizer) if resume else Progress()
        tracker = None
        if track:
            verify_history(progress, config, len(pilot.groups), identity["total_steps"])
            tracker = Tracker(identity, progress, pilot)
        print(json.dumps({"mode": mode, "starting_step": progress.step, "total": identity["total_steps"]}))
        fit(folder, identity, progress, config, Reranker(tokenizer, model), optimizer,
            pilot, cache, issues, limit, tracker)
        print(f"Completed updates: {progress.step}. Report: {folder / 'progress.json'}")


def main() -> None:
    """A limit counts new updates. Ctrl+C preserves the last atomic snapshot."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", choices=("smoke", "pilot"), required=True)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--track", action="store_true", help="Log live updates to local MLflow")
    parser.add_argument("--limit", type=int, help="Maximum additional optimizer updates")
    args = parser.parse_args()
    if args.limit is not None and args.limit < 1:
        parser.error("--limit must be positive")
    try:
        run(args.run, args.resume, args.limit, track=args.track)
    except KeyboardInterrupt:
        parser.exit(130, "Interrupted. Resume from latest.pt if present, otherwise start again.\n")
    except psycopg.Error as error:
        parser.exit(1, f"Validation database read failed ({error.sqlstate or type(error).__name__}).\n")
    except (OSError, ValueError, KeyError, RuntimeError, GitHubError, duckdb.Error) as error:
        parser.exit(1, f"Training stopped: {error}\n")


if __name__ == "__main__":
    main()
