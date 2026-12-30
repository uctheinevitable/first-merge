"""Read paired validation exports without loading models or rerunning benchmarks."""

from dataclasses import dataclass
from itertools import combinations
import json
from math import isfinite
from pathlib import Path
from typing import Any


METRICS = (
    ("acc_at_5", "Acc@5", "percent"),
    ("recall_at_5", "Recall@5", "percent"),
    ("mrr", "MRR", "rank"),
    ("candidate_recall_at_50", "Candidate recall@50", "percent"),
    ("p50_ms", "Median latency", "ms"),
    ("p95_ms", "p95 latency", "ms"),
    ("index_seconds", "Index time", "minutes"),
    ("peak_mib", "Peak VRAM", "memory"),
)


@dataclass(frozen=True)
class Table:
    """Each column describes one run on exactly the same scored issues."""

    title: str
    paired: int
    columns: list[tuple[str, int, dict[str, float | None]]]
    intervals: list[tuple[str, float, float]]


def _number(value: Any) -> bool:
    return type(value) in (float, int) and isfinite(value)


def _table(data: dict[str, Any], kind: str, expected: int, paired: int) -> Table:
    """Normalize the two paired export formats and validate values before rendering."""
    if kind == "retrieval":
        title = "Retrieval · Fixed windows"
        names = {"bm25": "BM25", "dense": "Dense", "hybrid": "Hybrid"}
        runs, metrics, bounds = data["runs"], data["metrics"], data["intervals_95"]
        if data["model"] != "jinaai/jina-code-embeddings-0.5b":
            raise ValueError("Expected Jina retrieval")
        for key in names:
            if data["coverage"][key] != {"saved": expected, "scored": paired, "unpaired": 0}:
                raise ValueError("Incomplete retrieval coverage")
    else:
        if kind == "chunking":
            title, names = "Chunking · Hybrid", {"ast": "Python AST", "fixed": "Fixed 480/64"}
        else:
            title, names = "Embeddings · Hybrid", {"jina": "Jina Code", "bge": "BGE Small"}
        left, right = names
        runs = {key: data[f"{key}_run"] for key in names}
        metrics = data
        delta = f"{right}_minus_{left}"
        bounds = {delta: data[f"{delta}_95"]}
        if data["method"] != "hybrid" or any(
            data[f"{key}_saved"] != expected or data[f"{key}_only_scored"] != []
            for key in names
        ):
            raise ValueError("Incomplete hybrid comparison")

    columns = []
    intervals = []
    for key, label in names.items():
        if type(runs[key]) is not int or runs[key] < 1:
            raise ValueError("Invalid run ID")
        for field, _, unit in METRICS:
            value = metrics[key][field]
            if value is None and unit == "memory":
                continue
            if not _number(value) or value < 0 or (unit in ("percent", "rank") and value > 1):
                raise ValueError("Invalid metric")
        columns.append((label, runs[key], metrics[key]))
    for left, right in combinations(names, 2):
        low, high = bounds[f"{right}_minus_{left}"]["acc_at_5"]
        if not (_number(low) and _number(high) and -1 <= low <= high <= 1):
            raise ValueError("Invalid paired interval")
        intervals.append((f"{names[right]} − {names[left]}", low, high))
    return Table(title, paired, columns, intervals)


def comparisons(root: Path, digest: str, instances: set[str]) -> list[Table]:
    """Anchor all panels to one hybrid run. Ignore partial or unreadable exports."""
    expected = len(instances)
    tables: list[Table] = []
    shared = None
    for kind, anchor in (("retrieval", 2), ("chunking", 1), ("embeddings", 0)):
        try:
            paths = sorted(root.glob(f"{kind}-*.json"), key=lambda p: p.stat().st_mtime_ns,
                           reverse=True)
        except OSError:
            continue
        for path in paths:
            try:
                data = json.loads(path.read_text(encoding="utf-8"))
                if (data["scope"] != "Frozen validation subset" or data["manifest_sha256"] != digest
                        or data["expected"] != expected or data["bootstrap_draws"] != 2000):
                    continue
                ids = data["paired_ids"]
                if (not isinstance(ids, list) or not all(isinstance(i, str) and i for i in ids)
                        or not 0 < len(ids) <= expected or len(set(ids)) != len(ids)
                        or not set(ids) <= instances or len(ids) != data["paired"]):
                    continue
                table = _table(data, kind, expected, len(ids))
                _, run, metrics = table.columns[anchor]
                identity = (run, metrics, set(ids))
                if shared is not None and shared != identity:
                    continue
                shared = identity
                tables.append(table)
                break
            except (OSError, KeyError, TypeError, ValueError, OverflowError):
                # A report can be mid-write while the user refreshes the page.
                continue
        if shared is None:
            break
    return tables
