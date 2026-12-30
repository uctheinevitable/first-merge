"""Select provisional SWE-bench candidates before snapshot and patch checks."""

from collections import Counter, defaultdict
from dataclasses import asdict
from hashlib import sha256
import json
from pathlib import Path

from ml.data.split import (
    MANIFEST, Instance, Partition, build_split, freeze_manifest, manifest_bytes,
)

PILOT = MANIFEST.with_name("training-pilot-v1.json")
SIZE = 500


def _repo(row: Instance) -> str:
    return row.repo.strip().casefold()


def select(split: Partition, size: int = SIZE) -> list[Instance]:
    """Take one issue per active project per round, without replacement.

    A stable order lets larger runs retain the pilot as their prefix. Small
    projects run out naturally, so the pilot is not a proportional sample.
    """
    blocked = {name.strip().casefold() for name in split.excluded_repositories}
    blocked.update(_repo(row) for row in split.validation)
    groups: dict[str, list[Instance]] = defaultdict(list)
    seen: set[tuple[str, str]] = set()
    for row in split.training_pool:
        repo = _repo(row)
        key = (repo, row.instance_id.strip().casefold())
        if repo in blocked:
            raise ValueError(f"Held-out repository in training pool: {repo}")
        if key in seen:
            raise ValueError(f"Duplicate training issue: {key}")
        seen.add(key)
        groups[repo].append(row)
    if not 0 < size <= len(seen):
        raise ValueError(f"Requested {size} candidates from a pool of {len(seen)}")

    def rank(repo: str, issue: str = "") -> bytes:
        key = json.dumps([split.seed, repo, issue], separators=(",", ":"))
        return sha256(key.encode()).digest()

    # Pop from the end to avoid shifting a large repository's list each round.
    for rows in groups.values():
        rows.sort(key=lambda row: (rank(_repo(row), row.instance_id), row), reverse=True)
    active = sorted(groups, key=lambda name: (rank(name), name))
    selected: list[Instance] = []
    while active:
        for repo in active:
            selected.append(groups[repo].pop())
            if len(selected) == size:
                return selected
        active = [repo for repo in active if groups[repo]]
    raise AssertionError("Training pool exhausted before reaching the checked size")


def prepare(path: Path = MANIFEST) -> tuple[bytes, dict[str, object]]:
    """Reproduce Step 5 before selecting candidates. Never rewrite its manifest."""
    split = build_split()
    source = manifest_bytes(split)
    if path.read_bytes() != source:
        raise ValueError("Frozen Step 5 split differs. Check the dataset revisions.")
    selected = select(split)
    counts = Counter(map(_repo, split.training_pool))
    pilot = Counter(map(_repo, selected))
    payload = {
        "version": 1,
        "split_sha256": sha256(source).hexdigest(),
        "seed": split.seed,
        "sampling": "round-robin-sha256-v1",
        "candidates": [asdict(row) for row in selected],
    }
    data = (json.dumps(payload, sort_keys=True, indent=2) + "\n").encode()
    return data, {
        "seed": split.seed,
        "pool": len(split.training_pool),
        "repositories": len(counts),
        "pilot_candidates": len(selected),
        "by_repository": {
            repo: {"pool": counts[repo], "pilot": pilot[repo]} for repo in sorted(counts)
        },
    }


if __name__ == "__main__":
    data, summary = prepare()
    digest = freeze_manifest(data, PILOT)
    print(json.dumps(summary, indent=2))
    print(f"Manifest: {PILOT}")
    print(f"SHA-256: {digest}")
