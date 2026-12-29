"""Sample data. Temporary ZIPs, rollback-only PostgreSQL and no GitHub requests."""

import json
from pathlib import Path
from unittest.mock import Mock
from zipfile import ZipFile

import psycopg
import pytest

from backend.index import benchmark as bench
from backend.ingest.snapshot import Snapshot


NAME = "demo/project"


@pytest.fixture
def snapshot(tmp_path: Path) -> Snapshot:
    sha = "a" * 40
    path = tmp_path / "source.zip"
    with ZipFile(path, "w") as archive:
        prefix = f"project-{sha}/"
        archive.writestr(prefix + "demo.py", b"class Demo:\r\n    def run(self): pass\r\n")
        archive.writestr(prefix + "README.md", b"Intro\n# Usage\n")
        archive.writestr(prefix + "docs/setup.rst", b"Setup\n=====\n")
        archive.writestr(prefix + "broken.py", b"def (")
    return Snapshot(42, sha, path, True)


def assert_clean(db: psycopg.Connection) -> None:
    assert db.execute("SELECT current_schema()").fetchone() == ("sync_test",)
    assert db.execute("SELECT to_regnamespace('indexing_benchmark')").fetchone() == (None,)
    assert db.execute("SELECT count(*) FROM repositories").fetchone() == (0,)


def test_benchmark_report_and_isolation(
    db: psycopg.Connection, snapshot: Snapshot, tmp_path: Path
) -> None:
    root = tmp_path / "reports"
    target = bench.benchmark(db, NAME, snapshot, root=root)
    report = json.loads(target.read_text(encoding="utf-8"))
    assert report["commit_sha"] == snapshot.commit_sha
    fresh, repeat = report["fresh"], report["repeat"]
    for run in (fresh, repeat):
        result = run["result"]
        assert (result["files"], result["chunks"], result["sections"]) == (3, 2, 3)
        assert len(result["skipped"]) == 1
        assert run["seconds"] >= 0
        assert run["cache_bytes"] > 0 and run["postgres_bytes"] > 0
    assert fresh["result"]["cache_hits"] == fresh["result"]["unchanged"] == 0
    assert repeat["result"]["cache_hits"] == repeat["result"]["unchanged"] == 3
    assert report["verified_citations"] == 5
    assert report["fresh_total_bytes"] == (
        snapshot.archive.stat().st_size + fresh["cache_bytes"] + fresh["postgres_bytes"]
    )
    assert list(root.iterdir()) == [target]
    assert_clean(db)


def test_wrong_source_text_rejects_report(
    db: psycopg.Connection, snapshot: Snapshot, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    root = tmp_path / "reports"
    original = bench.index_snapshot

    def damaged(
        conn: psycopg.Connection, name: str, source: Snapshot, *, cache_root: Path
    ) -> bench.IndexResult:
        result = original(conn, name, source, cache_root=cache_root)
        conn.execute("UPDATE chunks SET content = 'wrong'")
        return result

    monkeypatch.setattr(bench, "index_snapshot", damaged)
    with pytest.raises(bench.VerificationError, match="Citation mismatch"):
        bench.benchmark(db, NAME, snapshot, root=root)
    assert not list(root.iterdir())
    assert_clean(db)


def test_count_mismatch_rolls_back(
    db: psycopg.Connection, snapshot: Snapshot, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(bench.sql, "counts", Mock(return_value=(0, 0, 0)))
    with pytest.raises(bench.VerificationError, match="counts differ"):
        bench.benchmark(db, NAME, snapshot, root=tmp_path / "reports")
    assert_clean(db)


def test_refuse_main_database(snapshot: Snapshot, tmp_path: Path) -> None:
    conn = Mock()
    conn.info.dbname = "firstmerge"
    with pytest.raises(bench.VerificationError, match="firstmerge_test"):
        bench.benchmark(conn, NAME, snapshot, root=tmp_path / "reports")
    conn.execute.assert_not_called()
