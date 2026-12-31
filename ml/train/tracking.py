"""Project training progress into local MLflow without uploading weights or source text."""

import argparse
from hashlib import sha256
import json
from math import isfinite
import os
from pathlib import Path
from statistics import fmean
from time import time_ns
from typing import TYPE_CHECKING

from ml.data.training_store import ROOT, encode
from ml.train.checkpoint import Progress
from ml.train.dataset import Pilot, load_pilot


if TYPE_CHECKING:
    from mlflow import MlflowClient


STORE = ROOT.parent / "mlflow"
EXPERIMENT = "FirstMerge reranker"
RAW_KEYS = ("loss", "learning_rate", "groups_per_second", "peak_allocated_bytes", "peak_reserved_bytes")
UPDATE_KEYS = (*RAW_KEYS, "mean_group_weight", "normalized_loss")
VALIDATION_KEYS = ("validation_mrr", "validation_issues")
type History = dict[tuple[str, int], float]


def metrics(row: dict, weights: tuple[float, ...]) -> History:
    """Compute a display-only weighted mean. Backpropagation keeps its original scale."""
    step = row["step"]
    if "mrr" in row:
        values = {"validation_mrr": row["mrr"], "validation_issues": row["issues"]}
    else:
        indices = row["groups"]
        if not indices or any(not 0 <= i < len(weights) for i in indices):
            raise ValueError("Invalid training group indices")
        mean = fmean(weights[i] for i in indices)
        if not isfinite(mean) or mean <= 0:
            raise ValueError("Invalid mean group weight")
        values = {key: row[key] for key in RAW_KEYS}
        values.update(mean_group_weight=mean, normalized_loss=row["loss"] / mean)
    if step < 1 or not all(isfinite(value) for value in values.values()):
        raise ValueError("Invalid training metric")
    return {(key, step): float(value) for key, value in values.items()}


def history(progress: Progress, weights: tuple[float, ...]) -> History:
    """Updates and validations can share a step, never the same metric and step."""
    points = {}
    for row in (*progress.updates, *progress.validations):
        batch = metrics(row, weights)
        if points.keys() & batch.keys():
            raise ValueError("Repeated metric step")
        points.update(batch)
    return points


def local_client(directory: Path = STORE) -> "MlflowClient":
    """Force a local SQLite backend even if the shell has another tracking URI."""
    os.environ["MLFLOW_DISABLE_TELEMETRY"] = "true"
    directory.mkdir(parents=True, exist_ok=True)
    uri = "sqlite:///" + (directory.resolve() / "tracking.db").as_posix()
    os.environ["MLFLOW_TRACKING_URI"] = uri
    os.environ["MLFLOW_REGISTRY_URI"] = uri
    try:
        from mlflow import MlflowClient
    except ModuleNotFoundError as error:
        raise RuntimeError("Tracking requires the optional requirements-tracking.txt packages") from error
    return MlflowClient(tracking_uri=uri, registry_uri=uri)


def read_points(client: "MlflowClient", run_id: str) -> History:
    """Read all steps, since the run summary exposes only the latest metric values."""
    points = {}
    for name in (*UPDATE_KEYS, *VALIDATION_KEYS):
        for item in client.get_metric_history(run_id, name):
            key = (name, item.step)
            if key in points:
                raise ValueError("Duplicate MLflow metric step")
            points[key] = item.value
    return points


class Tracker:
    """Use one run per compatible history. Checkpoint progress is authoritative."""

    def __init__(
        self, identity: dict, progress: Progress, pilot: Pilot, directory: Path = STORE,
    ) -> None:
        if (identity["selection"], identity["dataset"]) != (pilot.selection_sha256, pilot.dataset_sha256):
            raise ValueError("Training report differs from the current pilot")
        self.weights = tuple(group.weight for group in pilot.groups)
        expected = history(progress, self.weights)
        client = self.client = local_client(directory)
        from mlflow.entities import Param

        experiment = client.get_experiment_by_name(EXPERIMENT)
        experiment_id = experiment.experiment_id if experiment else client.create_experiment(
            EXPERIMENT, artifact_location=(directory.resolve() / "artifacts").as_uri(),
        )
        key = sha256(encode(identity)).hexdigest()
        runs = client.search_runs(
            [experiment_id], filter_string=f"tags.firstmerge_key = '{key}'",
            order_by=["attributes.start_time DESC"], max_results=1,
        )
        existing = {}
        if runs:
            existing = read_points(client, runs[0].info.run_id)
        if runs and all(expected.get(k) == v for k, v in existing.items()):
            self.run_id = runs[0].info.run_id
        else:
            # A crash can leave live observations ahead of the durable checkpoint.
            # Preserve that attempt separately instead of merging replayed timings.
            if runs and runs[0].info.status == "RUNNING":
                client.set_terminated(runs[0].info.run_id, status="KILLED")
            existing = {}
            run = client.create_run(experiment_id, run_name=identity["mode"],
                                    tags={"firstmerge_key": key})
            self.run_id = run.info.run_id
        params = {k: v for k, v in identity.items() if k != "config"}
        params.update(identity["config"])
        known = client.get_run(self.run_id).data.params
        missing = [Param(k, str(v)) for k, v in params.items() if k not in known]
        if missing:
            client.log_batch(self.run_id, params=missing, synchronous=True)
        self._write({k: v for k, v in expected.items() if k not in existing})
        self.total = identity["total_steps"]
        print(f"MLflow run {self.run_id} | restored {len(existing)} metric points", flush=True)

    def _write(self, points: History) -> None:
        """Use optimizer step on the horizontal axis, including imported smoke data."""
        from mlflow.entities import Metric

        stamp = time_ns() // 1_000_000
        rows = [Metric(key, value, stamp, step) for (key, step), value in points.items()]
        for start in range(0, len(rows), 500):
            self.client.log_batch(self.run_id, metrics=rows[start:start + 500], synchronous=True)

    def log(self, row: dict) -> None:
        """Record one live update or validation from the main training thread."""
        self._write(metrics(row, self.weights))

    def finish(self, progress: Progress) -> None:
        """Leave intentionally paused runs open until their final validation."""
        if progress.best:
            self.client.set_tag(self.run_id, "best_step", str(progress.best["step"]))
        if progress.stopped or (progress.step == self.total and progress.validations
                                and progress.validations[-1]["step"] == self.total):
            if self.client.get_run(self.run_id).info.status == "RUNNING":
                self.client.set_terminated(self.run_id)


def main() -> None:
    """Preview or import a saved report without loading a classifier or checkpoint."""
    from ml.train.fit import RUNS, TrainingConfig, verify_history

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", required=True, choices=("smoke", "pilot"))
    parser.add_argument("--sync", action="store_true", help="Write to the local MLflow database")
    args = parser.parse_args()
    report = json.loads((RUNS / args.run / "progress.json").read_bytes())
    pilot = load_pilot()
    identity = report["identity"]
    if (identity["mode"] != args.run or identity["dataset"] != pilot.dataset_sha256
            or identity["selection"] != pilot.selection_sha256):
        parser.error("Run or pilot identity differs from the report")
    progress = Progress(**report["progress"])
    verify_history(progress, TrainingConfig(**identity["config"]), len(pilot.groups), identity["total_steps"])
    weights = tuple(g.weight for g in pilot.groups)
    points = history(progress, weights)
    for row in progress.updates:
        step = row["step"]
        print(f"Update {step} | loss {row['loss']:.5f} | normalized {points['normalized_loss', step]:.5f}")
    print(f"Metric points: {len(points)} | best: {progress.best}")
    if args.sync:
        tracker = Tracker(identity, progress, pilot)
        tracker.finish(progress)
        if read_points(tracker.client, tracker.run_id) != points:
            parser.error("MLflow history differs from the saved report")
        print(f"Verified {len(points)} local metric points")


if __name__ == "__main__":
    main()
