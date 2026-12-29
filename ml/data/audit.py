"""Audit benchmark instances without using patches or hints."""

from collections import Counter
from dataclasses import asdict, dataclass
from hashlib import sha256
import json
from pathlib import Path

import duckdb

from ml.data.benchmarks import DATASETS, acquire


type Key = tuple[str, str]


@dataclass(frozen=True)
class Split:
    rows: int
    texts: dict[Key, set[str]]
    missing_text: set[Key]


def read_split(path: Path) -> Split:
    """Group fingerprints by case-insensitive repository and instance ID without retaining prose."""
    texts: dict[Key, set[str]] = {}
    missing: set[Key] = set()
    count = 0
    with duckdb.connect(":memory:") as db:
        cursor = db.execute(
            "SELECT repo, instance_id, problem_statement FROM read_parquet(?)",
            [str(path)],
        )
        while batch := cursor.fetchmany(512):
            for repo, instance, problem in batch:
                count += 1
                key = ((repo or "").strip().casefold(), (instance or "").strip().casefold())
                if not all(key):
                    raise ValueError(f"{path.name} has a missing repository or instance ID")
                fingerprints = texts.setdefault(key, set())
                normalized = " ".join((problem or "").split())
                if normalized:
                    fingerprints.add(sha256(normalized.encode()).hexdigest())
                else:
                    missing.add(key)
    if not count:
        raise ValueError(f"{path.name} is empty")
    return Split(count, texts, missing)


@dataclass(frozen=True)
class Audit:
    summary: dict[str, int]
    repositories: dict[str, dict[str, int]]


def compare(train: Split, test: Split) -> Audit:
    """Count each training instance once even when both its ID and issue text match."""
    train_counts = Counter(repo for repo, _ in train.texts)
    test_counts = Counter(repo for repo, _ in test.texts)
    shared = train_counts.keys() & test_counts.keys()
    same_id = train.texts.keys() & test.texts.keys()
    test_texts = {
        (repo, digest)
        for (repo, _), hashes in test.texts.items()
        for digest in hashes
    }
    same_text = {
        key for key, hashes in train.texts.items()
        if any((key[0], digest) in test_texts for digest in hashes)
    }
    overlap = same_id | same_text
    conflicts = {key for key, hashes in train.texts.items() if len(hashes) > 1}
    remaining = train.texts.keys() - overlap - train.missing_text - conflicts
    eligible = Counter(repo for repo, _ in remaining)
    excluded = Counter(repo for repo, _ in overlap)
    summary = {
        "train_rows": train.rows, "test_rows": test.rows,
        "train_instances": len(train.texts), "test_instances": len(test.texts),
        "train_duplicate_rows": train.rows - len(train.texts),
        "test_duplicate_rows": test.rows - len(test.texts),
        "train_repositories": len(train_counts), "test_repositories": len(test_counts),
        "shared_repositories": len(shared),
        "matching_ids": len(same_id), "matching_text": len(same_text),
        "possible_shared_instances": len(overlap),
        "train_missing_text": len(train.missing_text),
        "test_missing_text": len(test.missing_text),
        "train_conflicting_text": len(conflicts),
        "eligible_instances": len(remaining),
        "eligible_repositories": len(eligible),
        "eligible_without_shared_repositories": sum(
            n for repo, n in eligible.items() if repo not in shared
        ),
        "remaining_unshared_repositories": len(eligible.keys() - shared),
    }
    repositories = {
        repo: {
            "train": train_counts[repo], "test": test_counts[repo],
            "overlap": excluded[repo], "eligible": eligible[repo],
        }
        for repo in sorted(train_counts.keys() | test_counts.keys())
    }
    return Audit(summary, repositories)


def audit() -> Audit:
    train, test = DATASETS
    return compare(read_split(acquire(train)[0]), read_split(acquire(test)[0]))


if __name__ == "__main__":
    report = audit()
    destination = Path(__file__).resolve().parents[2] / "caches" / "datasets" / "audit.json"
    payload = asdict(report) | {"sources": [asdict(source) for source in DATASETS]}
    destination.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(json.dumps(report.summary, indent=2))
    print(f"Full per-repository report saved to {destination}")
