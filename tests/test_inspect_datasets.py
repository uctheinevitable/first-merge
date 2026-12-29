"""Offline tests using Sample data only."""

from email.message import Message
from hashlib import sha256
from io import BytesIO
from pathlib import Path
from unittest.mock import Mock
from urllib.error import HTTPError

import duckdb
import pytest

from ml.data import benchmarks
from ml.data.inspect_datasets import inspect_split


DATA = b"Sample data"
SOURCE = benchmarks.Dataset("sample/data", "train", "v1", sha256(DATA).hexdigest(), len(DATA))


def test_retry_and_cache(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    limited = HTTPError(SOURCE.url, 429, "Limited", Message(), None)
    request = Mock(side_effect=[limited, BytesIO(DATA)])
    pause = Mock()
    monkeypatch.setattr(benchmarks, "urlopen", request)
    monkeypatch.setattr(benchmarks, "sleep", pause)
    path, cached = benchmarks.acquire(SOURCE, tmp_path)
    assert not cached and path.read_bytes() == DATA
    assert benchmarks.acquire(SOURCE, tmp_path) == (path, True)
    assert request.call_count == 2
    pause.assert_called_once_with(2)


@pytest.mark.parametrize("body", [DATA[:-1], DATA.upper(), DATA + b"!"])
def test_bad_download_never_published(
    body: bytes, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(benchmarks, "urlopen", Mock(return_value=BytesIO(body)))
    with pytest.raises(ValueError):
        benchmarks.acquire(SOURCE, tmp_path)
    assert not any(path.is_file() for path in tmp_path.rglob("*"))


def test_preview_omits_answers(tmp_path: Path) -> None:
    path = tmp_path / "sample.parquet"
    with duckdb.connect(":memory:") as db:
        db.sql("""
            SELECT 'sample/data' AS repo, 'sample-1' AS instance_id,
                   'abc' AS base_commit, 'Sample data' AS problem_statement,
                   'private answer' AS patch, 'private hint' AS hints_text
        """).write_parquet(str(path))
    report = inspect_split(path)
    assert report["rows"] == 1
    assert report["first_record"] == {
        "repo": "sample/data", "instance_id": "sample-1", "base_commit": "abc",
    }
    assert "private" not in str(report)


def test_missing_fields(tmp_path: Path) -> None:
    path = tmp_path / "sample.parquet"
    with duckdb.connect(":memory:") as db:
        db.sql("SELECT 'Sample data' AS repo").write_parquet(str(path))
    with pytest.raises(ValueError, match="base_commit"):
        inspect_split(path)
