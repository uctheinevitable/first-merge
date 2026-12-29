"""Offline split checks using Sample data."""

from collections import Counter
from dataclasses import replace
import json
from pathlib import Path

import duckdb
import pytest

from ml.data.split import freeze, partition


type Row = tuple[str, str, str, str]


def sample() -> list[Row]:
    return [
        (f"Org/R{i}", f"Org__R{i}-{j}", f"Sample data {i}-{j}", "a" * 40)
        for i in range(7) for j in range(30)
    ]


def parquet(path: Path, rows: list[Row]) -> Path:
    with duckdb.connect(":memory:") as db:
        db.execute("""
            CREATE TABLE sample(repo VARCHAR, instance_id VARCHAR,
                                problem_statement VARCHAR, base_commit VARCHAR)
        """)
        db.executemany("INSERT INTO sample VALUES (?, ?, ?, ?)", rows)
        db.table("sample").write_parquet(str(path))
    return path


@pytest.fixture
def test_set(tmp_path: Path) -> Path:
    return parquet(tmp_path / "test.parquet", [("org/r0", "other", "Sample data", "b" * 40)])


def test_whole_repositories_and_exact_quota(tmp_path: Path, test_set: Path) -> None:
    rows = sample() + [("Org/Blank", "empty", " ", "b" * 40)]
    split = partition(parquet(tmp_path / "train.parquet", rows), test_set)
    counts = Counter(row.repo for row in split.validation)
    training = {row.repo for row in split.training_pool}
    assert split.excluded_repositories == ["org/r0"]
    assert "Org/R0" not in training | set(counts)
    assert training.isdisjoint(counts)
    assert sorted(counts.values()) == [25] * 4
    assert len({row.instance_id for row in split.validation}) == 100
    assert len(split.training_pool) == 60
    assert split.held_out_unused == 20
    assert all(row.base_commit == "a" * 40 for row in split.validation)


def test_reproducible_across_row_order(tmp_path: Path, test_set: Path) -> None:
    train = parquet(tmp_path / "train.parquet", sample())
    reverse = parquet(tmp_path / "reverse.parquet", sample()[::-1])
    split = partition(train, test_set)
    assert split == partition(reverse, test_set)
    assert split.validation != partition(train, test_set, seed=43).validation


def test_manifest_is_repeatable_and_protected(tmp_path: Path, test_set: Path) -> None:
    split = partition(parquet(tmp_path / "train.parquet", sample()), test_set)
    path = tmp_path / "split.json"
    digest = freeze(split, path)
    assert freeze(split, path) == digest
    original = path.read_bytes()
    assert len(json.loads(original)["validation"]) == 100
    assert b"Sample data" not in original
    with pytest.raises(ValueError, match="Frozen split differs"):
        freeze(replace(split, seed=43), path)
    assert path.read_bytes() == original


@pytest.mark.parametrize("size, reason", [(120, "Too few"), (150, "No separate")])
def test_insufficient_repositories(tmp_path: Path, test_set: Path, size: int, reason: str) -> None:
    with pytest.raises(ValueError, match=reason):
        partition(parquet(tmp_path / "train.parquet", sample()[:size]), test_set)


def test_duplicate_instances_rejected(tmp_path: Path, test_set: Path) -> None:
    with pytest.raises(ValueError, match="Duplicate"):
        partition(parquet(tmp_path / "train.parquet", sample() * 2), test_set)


def test_invalid_commit_rejected(tmp_path: Path, test_set: Path) -> None:
    rows = sample() + [("Org/Bad", "bad", "Sample data", "HEAD")]
    with pytest.raises(ValueError, match="base_commit"):
        partition(parquet(tmp_path / "train.parquet", rows), test_set)
