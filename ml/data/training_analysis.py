"""Audit the completed pilot offline and derive a reproducible Step 9 selection."""

from collections import Counter, defaultdict
from dataclasses import dataclass
from hashlib import sha256
import json
from math import ceil
from pathlib import Path
from statistics import median

import duckdb

from backend.index.python_chunks import PythonChunk
from ml.data.groups import TrainingGroup
from ml.data.history import Case
from ml.data.leakage import audited_cases, check_groups
from ml.data.negatives import NEGATIVES, Negative
from ml.data.patch_mapping import Edit, Positive
from ml.data.split import Instance, freeze_manifest
from ml.data.training_pool import PILOT
from ml.data.training_store import ROOT, Progress, encode


PLAN = ROOT.parent / "pilot-v1-selection.json"


@dataclass(frozen=True)
class Observation:
    """Retain fingerprints and counts, never a second in-memory copy of the dataset."""

    position: int
    instance: Instance
    reason: str | None
    text_key: str
    fingerprints: tuple[str, ...]


type GroupIndex = dict[tuple[int, int], TrainingGroup]


def observe(
    index: int, case: Case, row: dict, statement: str, *, collect: GroupIndex | None = None,
) -> Observation:
    """Check the original statement and optionally retain groups by position and offset."""
    if row["reason"] is not None:
        return Observation(index, case.instance, row["reason"], "", ())
    negatives = tuple(
        Negative(PythonChunk(**n["chunk"]), n["rank"], n["score"]) for n in row["negatives"]
    )
    groups = tuple(
        TrainingGroup(case.instance, row["issue"], Positive(
            PythonChunk(**p["chunk"]), tuple(Edit(**e) for e in p["edits"]),
        ), negatives)
        for p in row["positives"]
    )
    check_groups(case, statement, groups)
    if collect is not None:
        collect.update({(index, offset): group for offset, group in enumerate(groups)})
    # Only exact ordered model inputs count as duplicate groups. A shared
    # issue with a different patch can still supply distinct supervision.
    hashes = tuple(sha256(encode(g.pairs())).hexdigest() for g in groups)
    key = sha256(" ".join(statement.split()).encode()).hexdigest()
    return Observation(index, case.instance, None, key, hashes)


def analyze(rows: list[Observation]) -> tuple[dict, list[dict]]:
    """Keep the earliest copy and give each repository/text combination equal total weight."""
    repos: dict[str, Counter[str]] = defaultdict(Counter)
    positions: dict[tuple[str, str], list[int]] = defaultdict(list)
    owners: dict[str, int] = {}
    repeats: Counter[tuple[int, int]] = Counter()
    retained: list[tuple[int, int, tuple[str, str]]] = []
    accepted = []
    for row in sorted(rows, key=lambda r: r.position):
        repo = row.instance.repo.strip().casefold()
        counts = repos[repo]
        counts["pilot"] += 1
        if row.reason:
            counts["snapshot_limit"] += int(row.reason == "snapshot_limit")
            continue
        accepted.append(row)
        counts["accepted"] += 1
        counts["groups"] += len(row.fingerprints)
        key = (repo, row.text_key)
        positions[key].append(row.position)
        for offset, digest in enumerate(row.fingerprints):
            if digest in owners:
                repeats[owners[digest], row.position] += 1
                continue
            owners[digest] = row.position
            counts["selected"] += 1
            retained.append((row.position, offset, key))
    if not retained:
        raise ValueError("No eligible training groups")

    # Normalize weights to mean one over the full epoch. Step 9 should
    # multiply the per-group loss before accumulating gradients.
    sizes = Counter(key for _, _, key in retained)
    plan = [
        {"position": i, "positive_index": j, "weight": len(retained) / (len(sizes) * sizes[key])}
        for i, j, key in retained
    ]
    ranked = sorted(accepted, key=lambda r: (-len(r.fingerprints), r.position))
    values = sorted(len(r.fingerprints) for r in accepted)
    total = sum(values)
    columns = ("pilot", "accepted", "snapshot_limit", "groups", "selected")
    return {
        "repositories": {repo: {k: counts[k] for k in columns} for repo, counts in sorted(repos.items())},
        "groups_per_accepted_issue": {
            "median": median(values), "p95": values[ceil(.95 * len(values)) - 1],
            "max": max(values), "top_10_share_pct": round(100 * sum(values[-10:]) / total, 2),
            "histogram": dict(sorted(Counter(values).items())),
        },
        "largest_issues": [
            {"position": r.position, "id": r.instance.instance_id, "groups": len(r.fingerprints)}
            for r in ranked[:10]
        ],
        "repeated_text_positions": [v for v in positions.values() if len(v) > 1],
        "duplicate_groups": [
            {"kept": a, "skipped": b, "groups": n} for (a, b), n in repeats.items()
        ],
        "selection": {
            "groups": len(plan), "pair_slots": len(plan) * (NEGATIVES + 1),
            "positions": len({i for i, _, _ in retained}), "repo_text_keys": len(sizes),
            "repositories": sum(c["selected"] > 0 for c in repos.values()),
        },
    }, plan


def review(*, collect: GroupIndex | None = None) -> tuple[dict, bytes]:
    """Recompute the selection from every frozen position.

    Training can supply an empty index to reuse the same checked objects.
    Discard it on failure and apply the selection before consuming any groups.
    The standalone audit retains only fingerprints and counts.
    """
    train, cases, split = audited_cases()
    pilot = sha256(PILOT.read_bytes()).hexdigest()
    progress = Progress()
    rows = []
    with duckdb.connect(":memory:") as db:
        db.execute("CREATE TABLE wanted(repo VARCHAR, instance_id VARCHAR, base_commit VARCHAR)")
        db.executemany("INSERT INTO wanted VALUES (?, ?, ?)", [
            (c.instance.repo, c.instance.instance_id, c.instance.base_commit) for c in cases
        ])
        statements = {Instance(repo, key, sha): text for repo, key, sha, text in db.execute("""
            SELECT repo, instance_id, base_commit, problem_statement
            FROM read_parquet(?) JOIN wanted USING (repo, instance_id, base_commit)
        """, [str(train)]).fetchall()}
    for i, case in enumerate(cases, 1):
        row = progress.read(ROOT / f"{i:04d}.json", pilot, i, case)
        rows.append(observe(i, case, row, statements[case.instance], collect=collect))
    dataset = progress.report(len(cases))
    summary, plan = analyze(rows)
    data = encode({
        "version": 1, "dataset_sha256": dataset["dataset_sha256"],
        "policy": "first-exact-group-equal-repo-text-v1", "groups": plan,
    }) + b"\n"
    return {"split": split, "dataset": dataset, **summary,
            "selection_sha256": sha256(data).hexdigest()}, data


if __name__ == "__main__":
    try:
        report, data = review()
        freeze_manifest(data, PLAN)
        print(json.dumps(report, indent=2))
        print(f"Selection: {PLAN}")
    except (KeyError, TypeError, ValueError, OSError, duckdb.Error) as error:
        raise SystemExit(f"Pilot review stopped: {error}") from error
