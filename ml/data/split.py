"""Freeze the Step 5 validation subset and repository-disjoint training pool."""

from collections import Counter, defaultdict
from dataclasses import asdict, dataclass
from hashlib import sha256
import json
from pathlib import Path
import re
from tempfile import NamedTemporaryFile

import duckdb

from ml.data.audit import read_split
from ml.data.benchmarks import CACHE, DATASETS, acquire


SEED = 42
REPOSITORIES = 4
PER_REPO = 25
MANIFEST = CACHE / "split-v1.json"


@dataclass(frozen=True, order=True)
class Instance:
    repo: str
    instance_id: str
    base_commit: str


@dataclass(frozen=True)
class Partition:
    seed: int
    excluded_repositories: list[str]
    validation: list[Instance]
    training_pool: list[Instance]
    held_out_unused: int

    def summary(self) -> dict[str, object]:
        return {
            "seed": self.seed,
            "excluded_shared_repositories": len(self.excluded_repositories),
            "validation_instances": len(self.validation),
            "validation_by_repo": dict(Counter(row.repo for row in self.validation)),
            "held_out_unused": self.held_out_unused,
            "training_repositories": len({row.repo.casefold() for row in self.training_pool}),
            "training_candidates": len(self.training_pool),
        }


def candidates(train: Path, test: Path) -> tuple[list[Instance], list[str]]:
    """Exclude entire test repositories while preserving original IDs for later joins."""
    source = read_split(train)
    if source.rows != len(source.texts):
        raise ValueError("Duplicate training IDs. Review the dataset audit.")
    test_repos = {repo for repo, _ in read_split(test).texts}
    shared = sorted({repo for repo, _ in source.texts} & test_repos)
    rows: list[Instance] = []
    with duckdb.connect(":memory:") as db:
        records = db.execute(
            "SELECT repo, instance_id, base_commit FROM read_parquet(?)", [str(train)]
        ).fetchall()
    for repo, instance_id, commit in records:
        key = (repo.strip().casefold(), instance_id.strip().casefold())
        if key[0] in test_repos or key in source.missing_text:
            continue
        if not re.fullmatch(r"[a-fA-F0-9]{40}", commit or ""):
            raise ValueError(f"Invalid base_commit for {instance_id!r}")
        rows.append(Instance(repo, instance_id, commit))
    return rows, shared


def partition(train: Path, test: Path, seed: int = SEED) -> Partition:
    """Balance validation by project and keep unused holdouts out of the training pool."""
    rows, shared = candidates(train, test)
    groups: dict[str, list[Instance]] = defaultdict(list)
    for row in rows:
        groups[row.repo.strip().casefold()].append(row)

    # Stable ordering across processes and Parquet row orders.
    def rank(repo: str, instance_id: str = "") -> bytes:
        key = json.dumps([seed, repo, instance_id], separators=(",", ":"))
        return sha256(key.encode()).digest()

    available = [repo for repo, group in groups.items() if len(group) >= PER_REPO]
    if len(available) < REPOSITORIES:
        raise ValueError("Too few repositories with 25 eligible instances each")
    reserved = sorted(available, key=lambda repo: (rank(repo), repo))[:REPOSITORIES]
    validation: list[Instance] = []
    for repo in reserved:
        ordered = sorted(groups[repo], key=lambda row: (rank(repo, row.instance_id), row))
        validation.extend(ordered[:PER_REPO])
    training = sorted(row for repo, group in groups.items() if repo not in reserved for row in group)
    if not training:
        raise ValueError("No separate training repositories remain")
    return Partition(seed, shared, validation, training, len(rows) - len(validation) - len(training))


def build_split() -> Partition:
    train, test = DATASETS
    return partition(acquire(train)[0], acquire(test)[0])


def manifest_bytes(split: Partition) -> bytes:
    """Fix key ordering and line endings so Windows and Linux produce identical bytes."""
    payload = {
        "version": 1,
        "sources": [asdict(source) for source in DATASETS],
        **asdict(split),
    }
    return (json.dumps(payload, sort_keys=True, indent=2) + "\n").encode()


def freeze(split: Partition, path: Path = MANIFEST) -> str:
    """Preserve the original Step 5 split and return its content digest."""
    return freeze_manifest(manifest_bytes(split), path)


def freeze_manifest(data: bytes, path: Path) -> str:
    """Publish complete bytes once. Identical reruns share the same SHA-256."""
    path.parent.mkdir(parents=True, exist_ok=True)
    # Publish a complete file without overwriting a previously frozen sample.
    with NamedTemporaryFile(dir=path.parent, delete=False) as temp:
        partial = Path(temp.name)
    try:
        partial.write_bytes(data)
        try:
            path.hardlink_to(partial)
        except FileExistsError:
            if path.read_bytes() != data:
                raise ValueError(
                    f"Frozen split differs. Review the seed and sources before changing it. {path}"
                )
    finally:
        partial.unlink(missing_ok=True)
    return sha256(data).hexdigest()


if __name__ == "__main__":
    result = build_split()
    digest = freeze(result)
    print(json.dumps(result.summary(), indent=2))
    print(f"Manifest: {MANIFEST}")
    print(f"SHA-256: {digest}")
