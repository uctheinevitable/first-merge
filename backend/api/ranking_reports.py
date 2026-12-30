"""Join offline ranking exports without importing model or training code."""

from dataclasses import dataclass
import json
from math import isclose, isfinite
from pathlib import Path
from typing import Any

from backend.api.comparisons import METRICS


@dataclass(frozen=True)
class RankingReport:
    """Only validated display fields cross into the template."""

    run: int
    paired: int
    columns: list[tuple[str, dict[str, float]]]
    changes: list[tuple[str, int, int, float, float]]
    warnings: list[tuple[str, int, int, float | None]]
    coverage: float
    missing: int
    below: int


def _count(n: Any, total: int) -> int:
    if type(n) is not int or not 0 <= n <= total:
        raise ValueError("Invalid issue count")
    return n


def _number(n: Any, low: float = 0, high: float = 1) -> float:
    if type(n) not in (int, float) or not isfinite(n) or not low <= n <= high:
        raise ValueError("Invalid metric")
    return float(n)


def _bundle(root: Path, run: int, digest: str, instances: set[str]) -> RankingReport:
    """Reject mixed runs even when aggregate scores or sample sizes coincide."""
    def load(prefix: str) -> dict[str, Any]:
        data = json.loads((root / f"{prefix}-{run}.json").read_text(encoding="utf-8"))
        if data["run_id"] != run or data["manifest"] != digest:
            raise ValueError("Wrong validation run")
        return data

    audit, trace, confidence = (load(name) for name in
                                ("rerank-analysis", "traceback-boost", "confidence"))
    excluded = audit["excluded"]
    paired = len(instances) - len(excluded)
    if (audit["method"] != "hybrid_reranked" or paired < 1 or not isinstance(excluded, dict)
            or trace["before"] != audit["before"] or confidence["excluded"] != excluded
            or confidence["scored"] != paired or confidence["stage"] != "candidate"
            or confidence["rrf_k"] != 60 or confidence["depth"] != 50):
        raise ValueError("Incompatible ranking reports")

    columns = []
    for label, scores in (("Hybrid", audit["before"]), ("Hybrid + BGE", audit["after"]),
                          ("Traceback boost", trace["after"])):
        if (scores["scored"] != paired or scores["candidate_recall_at_50"]
                != audit["before"]["candidate_recall_at_50"]):
            raise ValueError("Different shortlists")
        columns.append((label, {key: _number(scores[key], 0, float("inf") if kind == "ms" else 1)
                                for key, _, kind in METRICS[:6]}))

    changes = []
    for label, data in (("Hybrid + BGE", audit), ("Traceback boost", trace)):
        if (data["paired"] != paired or data["excluded"] != excluded
                or not isinstance(data["issues"], dict) or len(data["issues"]) != paired
                or set(data["issues"]) != instances.difference(excluded)):
            raise ValueError("Different validation issues")
        kept, lost, gained, missed = (_count(data["transitions"][key], paired)
                                      for key in ("kept", "lost", "gained", "missed_both"))
        low, high = data["intervals_95"]["acc_at_5"]
        if (kept + lost + gained + missed != paired
                or not isclose((kept + lost) / paired, data["before"]["acc_at_5"])
                or not isclose((kept + gained) / paired, data["after"]["acc_at_5"])
                or _number(low, -1) > _number(high, -1)):
            raise ValueError("Inconsistent changes")
        changes.append((label, gained, lost, low, high))

    # Report the rule used in live briefs, even if another export selects a
    # different optimum. Revisit this binding when the live cutoff changes.
    choice, = [row for row in confidence["thresholds"] if row["cutoff"] == 2 / 70]
    warnings = []
    for label, key in (("No warning", "accepted"), ("Low confidence", "warned")):
        group = choice[key]
        count = _count(group["count"], paired)
        hits = _count(group["first_hits"], count)
        warnings.append((label, count, hits, hits / count if count else None))
    if sum(row[1] for row in warnings) != paired:
        raise ValueError("Incomplete warning groups")
    counts = audit["issue_counts"]
    return RankingReport(run, paired, columns, changes, warnings, warnings[0][1] / paired,
                         _count(counts["missing_target"], paired),
                         _count(counts["target_below_five"], paired))


def ranking_report(root: Path, digest: str, instances: set[str]) -> RankingReport | None:
    """Prefer the highest complete run ID. Partial exports cannot hide an older set."""
    try:
        runs = [int(suffix) for path in root.glob("rerank-analysis-*.json")
                if (suffix := path.stem.split("-")[-1]).isdecimal() and len(suffix) <= 19]
    except OSError:
        return None
    for run in sorted(runs, reverse=True):
        try:
            return _bundle(root, run, digest, instances)
        except (OSError, ValueError, TypeError, KeyError, OverflowError):
            continue
    return None
