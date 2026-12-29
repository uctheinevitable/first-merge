"""Sample data for the offline dataset audit."""

from pathlib import Path

import duckdb
import pytest

from ml.data.audit import Split, compare, read_split


def sample(tmp_path: Path, *rows: tuple[str, str, str | None]) -> Split:
    path = tmp_path / "sample.parquet"
    with duckdb.connect(":memory:") as db:
        db.execute("CREATE TABLE sample(repo VARCHAR, instance_id VARCHAR, problem_statement VARCHAR)")
        if rows:
            db.executemany("INSERT INTO sample VALUES (?, ?, ?)", rows)
        db.table("sample").write_parquet(str(path))
    return read_split(path)


def test_overlap_union_and_repository_policy(tmp_path: Path) -> None:
    train = sample(
        tmp_path,
        ("Org/A", "A-1", "Error  one"),
        ("org/a", "a-2", "Error two"),
        ("org/a", "a-3", "Old text"),
        ("org/a", "a-4", "Other"),
        ("org/b", "a-1", "Error one"),
    )
    test = sample(
        tmp_path,
        ("org/a", "a-1", "Error\none"),
        ("org/a", "a-5", "Error two"),
        ("org/a", "a-3", "Edited text"),
        ("org/c", "c-1", "Other"),
    )
    result = compare(train, test)
    assert result.summary["matching_ids"] == 2
    assert result.summary["matching_text"] == 2
    assert result.summary["possible_shared_instances"] == 3
    assert result.summary["shared_repositories"] == 1
    assert result.summary["eligible_instances"] == 2
    assert result.summary["eligible_without_shared_repositories"] == 1
    assert result.repositories["org/a"] == {"train": 4, "test": 3, "overlap": 3, "eligible": 1}
    assert result.repositories["org/c"]["train"] == 0
    assert "Edited text" not in repr(test)


def test_duplicates_conflicts_and_blank_text(tmp_path: Path) -> None:
    train = sample(
        tmp_path,
        ("org/a", "1", "Same"), ("org/a", "1", "Same"),
        ("org/a", "2", None), ("org/a", "3", "  "),
        ("org/a", "4", "First"), ("org/a", "4", "Second"),
    )
    test = sample(tmp_path, ("org/a", "5", None))
    summary = compare(train, test).summary
    assert summary["train_rows"] == 6
    assert summary["train_instances"] == 4
    assert summary["train_duplicate_rows"] == 2
    assert summary["train_missing_text"] == 2
    assert summary["train_conflicting_text"] == 1
    assert summary["test_missing_text"] == 1
    assert summary["matching_text"] == 0
    assert summary["eligible_instances"] == 1


@pytest.mark.parametrize("repo, instance", [(" ", "1"), ("org/a", "")])
def test_missing_identity(tmp_path: Path, repo: str, instance: str) -> None:
    with pytest.raises(ValueError, match="missing repository or instance ID"):
        sample(tmp_path, (repo, instance, "Sample data"))


def test_empty_split(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="empty"):
        sample(tmp_path)
