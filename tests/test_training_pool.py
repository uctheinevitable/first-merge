"""Sample data for pilot selection. No benchmark downloads or snapshots needed."""

import json
from pathlib import Path

import pytest

from ml.data import training_pool as pool
from ml.data.split import Instance, Partition, freeze_manifest, manifest_bytes


def sample() -> Partition:
    """Include a single-issue project to exercise uneven repository sizes."""
    rows = [
        Instance(repo, f"{repo}-{i}", "a" * 40)
        for repo, count in (("small", 1), ("medium", 3), ("large", 6))
        for i in range(count)
    ]
    return Partition(42, ["test"], [Instance("valid", "v", "b" * 40)], rows, 0)


def test_balanced_prefix_survives_reordering() -> None:
    split = sample()
    pilot = pool.select(split, 5)
    assert {row.repo for row in pilot[:3]} == {"small", "medium", "large"}
    assert {row.repo for row in pilot[3:]} == {"medium", "large"}
    split.training_pool.reverse()
    full = pool.select(split, 10)
    assert full[:5] == pilot
    assert len(set(full)) == 10


@pytest.mark.parametrize("repo", [" VALID ", "Test"])
def test_checks_entire_pool_before_sampling(repo: str) -> None:
    split = sample()
    split.training_pool.append(Instance(repo, "other", "a" * 40))
    with pytest.raises(ValueError, match="Held-out"):
        pool.select(split, 1)


def test_duplicate_issue_with_different_commit() -> None:
    split = sample()
    split.training_pool.append(Instance("Small", " SMALL-0 ", "c" * 40))
    with pytest.raises(ValueError, match="Duplicate"):
        pool.select(split, 1)


@pytest.mark.parametrize("size", [0, -1, 11])
def test_invalid_size(size: int) -> None:
    with pytest.raises(ValueError, match="Requested"):
        pool.select(sample(), size)


def test_pilot_is_bound_to_frozen_split(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    split = sample()
    split.training_pool.extend(Instance("large", f"extra-{i}", "d" * 40) for i in range(500))
    monkeypatch.setattr(pool, "build_split", lambda: split)
    source = tmp_path / "split.json"
    source.write_bytes(manifest_bytes(split))
    data, summary = pool.prepare(source)
    assert len(json.loads(data)["candidates"]) == summary["pilot_candidates"] == 500
    assert summary["pool"] == 510
    path = tmp_path / "pilot.json"
    assert freeze_manifest(data, path) == freeze_manifest(pool.prepare(source)[0], path)
    with pytest.raises(ValueError, match="Frozen split differs"):
        freeze_manifest(b"changed", path)
    assert path.read_bytes() == data
    source.write_bytes(b"changed")
    with pytest.raises(ValueError, match="Step 5"):
        pool.prepare(source)
