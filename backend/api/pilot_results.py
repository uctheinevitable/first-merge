"""Read the paired validation replay without importing PyTorch or opening weights."""

from dataclasses import asdict, dataclass
from hashlib import sha256
import json
from math import isclose, isfinite
from pathlib import Path

from ml.eval.metrics import score_issue, summarize


METHODS = {"hybrid": "Hybrid", "pretrained": "Pretrained BGE", "tuned": "Tuned BGE"}


@dataclass(frozen=True)
class Change:
    """Positive differences favor tuned BGE. Coverage intervals are fractions."""

    baseline: str
    gained: int
    lost: int
    intervals: dict[str, tuple[float, float]]


@dataclass(frozen=True)
class PilotResults:
    """Only the checked summary reaches the page. Keep individual paths in the export."""

    step: int
    paired: int
    columns: list[tuple[str, dict]]
    covered: dict[str, int]
    changes: list[Change]
    missing: int
    below: int


def _read(path: Path, training: Path, digest: str, targets: dict[str, list[str]]) -> PilotResults:
    """Bind the replay to this split, its cached shortlist and the saved best update."""
    report = json.loads(path.read_bytes())
    manifest = (training / "validation-run-8-v1" / "manifest.json").read_bytes()
    frozen = json.loads(manifest)
    pilot = json.loads((training / "runs" / "pilot" / "progress.json").read_bytes())
    identity = report["training"]
    best = report["best"]
    issues = report["issues"]
    excluded = {key: "no_target" for key, files in targets.items() if not files}
    paired = len(targets) - len(excluded)
    entries = dict(frozen["entries"])
    if (report["run"] != 8 or frozen["run"] != 8 or frozen["split_sha256"] != digest
            or identity["validation"] != sha256(manifest).hexdigest()
            or identity["mode"] != "pilot" or identity != pilot["identity"]
            or report["replay"]["bf16_autocast"] != identity["bf16"]
            or report["bootstrap"] != {"seed": 42, "draws": 2000}
            or best != pilot["best"] or best["issues"] != paired or best["step"] < 1
            or paired < 1 or report["paired"] != paired or report["excluded"] != excluded
            or len(frozen["entries"]) != len(targets) or entries.keys() != targets.keys()
            or {key for key, value in entries.items() if value == "no_target"} != excluded.keys()
            or not isinstance(issues, dict) or set(issues) != targets.keys() - excluded.keys()):
        raise ValueError("Different pilot or validation sample")

    # Reconstruct distinct-file ranks from the compact citation order. No model,
    # source text or database query is needed to check the displayed aggregates.
    scores = {key: [] for key in METHODS}
    missing = below = candidates = 0
    for key, issue in issues.items():
        files = targets[key]
        paths = [p["path"] for p in issue["candidates"]]
        if files != issue["targets"] or not 1 <= len(paths) <= 50:
            raise ValueError("Different repair targets or candidate count")
        candidates += len(paths)
        positions = list(range(1, len(paths) + 1))
        search = issue["rankings"]["hybrid"]["score"]["latency_ms"]
        for name in METHODS:
            row = issue["rankings"][name]
            order = row["input_ranks"]
            if (sorted(order) != positions or row["rerank_ms"] < 0
                    or (name == "hybrid" and (order != positions or row["rerank_ms"] != 0))):
                raise ValueError("Invalid shortlist order")
            ranked = [paths[i - 1] for i in order]
            score = score_issue(files, ranked, candidate_chunks=paths, latency_ms=search + row["rerank_ms"])
            if score is None or asdict(score) != row["score"]:
                raise ValueError("Inconsistent file scores")
            scores[name].append(score)
            if name == "tuned":
                missing += int(bool(set(files) - set(paths)))
                below += int(bool(set(files).intersection(list(dict.fromkeys(ranked))[5:])))

    metrics = {name: asdict(summarize(rows)) for name, rows in scores.items()}
    if (metrics != report["metrics"] or candidates != report["candidates"]
            or not isclose(metrics["tuned"]["mrr"], best["mrr"], abs_tol=1e-12)
            or report["tuned_miss_flags"].get("missing_target", 0) != missing
            or report["tuned_miss_flags"].get("target_below_five", 0) != below):
        raise ValueError("Inconsistent pilot totals")

    hits = {name: {i for i, score in enumerate(rows) if score.hits_at_5 == score.target_count}
            for name, rows in scores.items()}
    changes = []
    for name in ("hybrid", "pretrained"):
        comparison = report["comparisons"][f"tuned_minus_{name}"]
        before, after = hits[name], hits["tuned"]
        gained, lost = len(after - before), len(before - after)
        if comparison["transitions"] != {
            "gained": gained, "lost": lost, "kept": len(before & after),
            "missed_both": paired - len(before | after),
        }:
            raise ValueError("Invalid paired transitions")
        intervals = {}
        for metric in ("acc_at_5", "recall_at_5", "mrr"):
            low, high = comparison["intervals_95"][metric]
            delta = metrics["tuned"][metric] - metrics[name][metric]
            if (not isfinite(low) or not isfinite(high) or not -1 <= low <= high <= 1
                    or not isclose(comparison["delta"][metric], delta, abs_tol=1e-12)):
                raise ValueError("Invalid paired comparison")
            intervals[metric] = (low, high)
        changes.append(Change(METHODS[name], gained, lost, intervals))
    return PilotResults(best["step"], paired, [(label, metrics[key]) for key, label in METHODS.items()],
                        {k: len(v) for k, v in hits.items()}, changes, missing, below)


def pilot_results(
    reports: Path, training: Path, digest: str, targets: dict[str, list[str]],
) -> PilotResults | None:
    """A missing or inconsistent optional export must leave earlier results visible."""
    try:
        return _read(reports / "pilot-comparison.json", training, digest, targets)
    except (OSError, KeyError, TypeError, ValueError, AttributeError, OverflowError, IndexError):
        return None
