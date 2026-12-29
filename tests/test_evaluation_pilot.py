"""Sample data only. Use local archives and rollback-only PostgreSQL fixtures."""

from pathlib import Path
from unittest.mock import Mock
import warnings
from zipfile import ZipFile

import duckdb
import psycopg
import pytest

from backend.ingest.snapshot import Snapshot
from ml.data.history import Case
from ml.data.patches import Change
from ml.data.split import Instance
from ml.eval import pilot
from ml.eval.harness import issue_text, measure


ROW = Instance("demo/project", "demo__project-1", "a" * 40)
CASE = Case(ROW, (Change("parser.py", None),))


@pytest.fixture
def source(tmp_path: Path) -> Snapshot:
    path = tmp_path / "source.zip"
    with ZipFile(path, "w") as archive:
        prefix = f"project-{ROW.base_commit}/"
        archive.writestr(prefix + "parser.py", "def parse_widget(): pass\n")
        archive.writestr(prefix + "other.py", "def unrelated(): pass\n")
        archive.writestr(prefix + "README.md", "# parse_widget\n")
    return Snapshot(42, ROW.base_commit, path, True)


def test_only_exact_issue_text_is_used(tmp_path: Path) -> None:
    path = tmp_path / "sample.parquet"
    with duckdb.connect(":memory:") as db:
        db.execute("""
            CREATE TABLE sample(repo VARCHAR, instance_id VARCHAR, base_commit VARCHAR,
                                problem_statement VARCHAR, hints_text VARCHAR, patch VARCHAR)
        """)
        db.executemany("INSERT INTO sample VALUES (?, ?, ?, ?, ?, ?)", [
            (ROW.repo, ROW.instance_id, ROW.base_commit, "parse_widget", "hint", "answer"),
            (ROW.repo, ROW.instance_id, "b" * 40, "future text", "hint", "answer"),
        ])
        db.table("sample").write_parquet(str(path))
    assert issue_text(path, ROW) == "parse_widget"
    with pytest.raises(ValueError, match="problem statement"):
        issue_text(path, Instance(ROW.repo, ROW.instance_id, "c" * 40))


def test_search_cleanup_and_persistence(
    db: psycopg.Connection, source: Snapshot, tmp_path: Path,
) -> None:
    root = tmp_path / "scratch"
    result = measure(db, ROW, source, "parse_widget", root=root)
    assert (result.files, result.chunks, result.sections) == (3, 2, 1)
    assert [hit.path for hit in result.predictions] == ["parser.py"]
    assert result.indexing_seconds >= 0 and result.latency_ms >= 0
    assert result.cache_bytes > 0 and result.postgres_bytes > 0
    assert not list(root.iterdir())
    assert db.execute("SELECT current_schema()").fetchone() == ("sync_test",)
    assert db.execute("SELECT to_regnamespace('evaluation_pilot')").fetchone() == (None,)
    assert db.execute("SELECT count(*) FROM repository_snapshots").fetchone() == (0,)

    run = pilot.persist(db, CASE, result, manifest_hash="c" * 64, settings={"depth": 50})
    assert db.execute("""
        SELECT status, expected_count, hits_at_5, first_rank, candidate_hits_at_50
        FROM evaluation_runs r JOIN evaluation_results e ON r.id = e.run_id WHERE r.id = %s
    """, (run,)).fetchone() == ("completed", 1, 1, 1, 1)
    assert db.execute("""
        SELECT stage, path, position FROM retrieval_predictions ORDER BY stage
    """).fetchall() == [("candidate", "parser.py", 1), ("final", "parser.py", 1)]


def test_wrong_database_rejected_before_indexing(source: Snapshot, tmp_path: Path) -> None:
    conn = Mock()
    conn.info.dbname = "firstmerge"
    with pytest.raises(ValueError, match="firstmerge_test"):
        measure(conn, ROW, source, "query", root=tmp_path)
    conn.execute.assert_not_called()


def test_wrong_commit_rejected(db: psycopg.Connection, source: Snapshot, tmp_path: Path) -> None:
    wrong = Snapshot(42, "f" * 40, source.archive, True)
    with pytest.raises(ValueError, match="base commit"):
        measure(db, ROW, wrong, "query", root=tmp_path)


def test_excluded_position_never_downloads(monkeypatch: pytest.MonkeyPatch) -> None:
    fetch = Mock()
    monkeypatch.setattr(pilot, "load_cases", lambda: [Case(ROW, ())])
    monkeypatch.setattr(pilot, "fetch_snapshot", fetch)
    with pytest.raises(ValueError, match="No Python target"):
        pilot.pilot(1)
    fetch.assert_not_called()


def test_failed_search_cleans_up(
    db: psycopg.Connection, source: Snapshot, tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    root = tmp_path / "scratch"
    monkeypatch.setattr("ml.eval.harness.rank", Mock(side_effect=ValueError("ranking failed")))
    with pytest.raises(ValueError, match="ranking failed"):
        measure(db, ROW, source, "query", root=root)
    assert not list(root.iterdir())
    assert db.execute("SELECT to_regnamespace('evaluation_pilot')").fetchone() == (None,)


def test_historical_escape_warning_filter_is_scoped(
    db: psycopg.Connection, source: Snapshot, tmp_path: Path,
) -> None:
    with ZipFile(source.archive, "a") as archive:
        prefix = f"project-{ROW.base_commit}/"
        archive.writestr(prefix + "legacy.py", 'def pattern(): return "\\d"\n')
        archive.writestr(prefix + "broken.py", "def broken(")
    with warnings.catch_warnings(record=True) as captured:
        warnings.simplefilter("always", SyntaxWarning)
        result = measure(db, ROW, source, "parse_widget", root=tmp_path / "scratch")
        assert len(result.skipped) == 1 and "broken.py" in result.skipped[0]
        assert not any("invalid escape sequence" in str(w.message) for w in captured)
        warnings.warn("invalid escape sequence outside historical indexing", SyntaxWarning)
        assert "outside historical indexing" in str(captured[-1].message)
