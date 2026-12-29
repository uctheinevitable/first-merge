"""Sample data. Real chunkers, temporary ZIPs and the rollback-only db fixture."""

from pathlib import Path
from zipfile import ZipFile

import psycopg
import pytest

from backend.index.chunk_cache import VERSIONS
from backend.index.pipeline import IndexResult, index_snapshot
from backend.ingest.github import GitHubError
from backend.ingest.snapshot import Snapshot
from database.queries import indexing as sql


NAME = "demo/project"
SHA = "a" * 40
CODE = b"def demo(): return 1\n"


def archive(folder: Path, sources: dict[str, bytes], sha: str = SHA) -> Snapshot:
    path = folder / f"{sha}.zip"
    with ZipFile(path, "w") as output:
        for name, data in sources.items():
            output.writestr(f"project-{sha}/{name}", data)
    return Snapshot(42, sha, path, True)


def test_repeat_preserves_citations_and_issue_cache(db: psycopg.Connection, tmp_path: Path) -> None:
    db.execute("""
        INSERT INTO repositories (github_id, full_name, issues_synced_at)
        VALUES (42, 'demo/project', '2026-01-01 00:00:00+00')
    """)
    snapshot = archive(tmp_path, {
        "demo.py": CODE, "empty.py": b"", "README.md": b"Intro\n# Setup\n",
        "docs/run.rst": b"Tests\n=====\n",
    })
    first = index_snapshot(db, NAME, snapshot, cache_root=tmp_path)
    assert first == IndexResult(first.snapshot_id, 4, 1, 3, 0, 0, ())
    ids = db.execute("SELECT id FROM files ORDER BY id").fetchall()
    second = index_snapshot(db, NAME, snapshot, cache_root=tmp_path)
    assert second == IndexResult(first.snapshot_id, 4, 1, 3, 4, 4, ())
    assert db.execute("SELECT id FROM files ORDER BY id").fetchall() == ids
    assert db.execute("""
        SELECT s.commit_sha, f.path, c.symbol, c.start_line, c.end_line, c.content
        FROM chunks c JOIN files f ON f.id = c.file_id
        JOIN repository_snapshots s ON s.id = f.snapshot_id
    """).fetchall() == [(SHA, "demo.py", "demo", 1, 1, CODE.decode())]
    assert db.execute("""
        SELECT f.path, d.heading FROM documentation_sections d JOIN files f ON f.id = d.file_id
        ORDER BY f.path COLLATE "C", d.start_line
    """).fetchall() == [("README.md", None), ("README.md", "Setup"), ("docs/run.rst", "Tests")]
    assert db.execute("""
        SELECT issues_synced_at = '2026-01-01 00:00:00+00' FROM repositories
    """).fetchone() == (True,)


def test_history_reuses_identity(db: psycopg.Connection, tmp_path: Path) -> None:
    for sha in (SHA, "b" * 40):
        snapshot = archive(tmp_path, {"demo.py": CODE}, sha)
        index_snapshot(db, NAME, snapshot, cache_root=tmp_path)
    assert db.execute("""
        SELECT count(DISTINCT f.snapshot_id), count(*), count(DISTINCT c.chunk_id)
        FROM chunks c JOIN files f ON f.id = c.file_id
    """).fetchone() == (2, 2, 1)


def test_version_refresh_replaces_old_rows(
    db: psycopg.Connection, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    snapshot = archive(tmp_path, {"demo.py": CODE, "README.md": b"# Setup"})
    index_snapshot(db, NAME, snapshot, cache_root=tmp_path)
    db.execute("UPDATE chunks SET symbol = 'old'")
    monkeypatch.setitem(VERSIONS, ".py", "python-test")
    result = index_snapshot(db, NAME, snapshot, cache_root=tmp_path)
    assert result.unchanged == 1
    assert db.execute("""
        SELECT f.chunker_version, c.symbol FROM files f JOIN chunks c ON f.id = c.file_id
    """).fetchall() == [("python-test", "demo")]


def test_bad_sources_are_reported(db: psycopg.Connection, tmp_path: Path) -> None:
    snapshot = archive(tmp_path, {"bad.py": b"def (", "README.md": b"\xff", "ok.py": CODE})
    result = index_snapshot(db, NAME, snapshot, cache_root=tmp_path)
    assert len(result.skipped) == 2
    assert "bad.py" in result.skipped[0] and "README.md" in result.skipped[1]
    assert db.execute("SELECT path FROM files").fetchall() == [("ok.py",)]


def test_archive_failure_rolls_back(db: psycopg.Connection, tmp_path: Path) -> None:
    snapshot = archive(tmp_path, {"demo.py": CODE, "../outside.py": CODE})
    with pytest.raises(GitHubError, match="unsafe path"):
        index_snapshot(db, NAME, snapshot, cache_root=tmp_path)
    assert db.execute("SELECT count(*) FROM repositories").fetchone() == (0,)
    assert db.execute("SELECT count(*) FROM chunks").fetchone() == (0,)


def test_database_failure_rolls_back(
    db: psycopg.Connection, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    snapshot = archive(tmp_path, {"demo.py": CODE, "README.md": b"# Setup"})
    monkeypatch.setattr(sql, "INSERT_DOCS", sql.INSERT_DOCS.replace("heading", "missing_column"))
    with pytest.raises(psycopg.errors.UndefinedColumn):
        index_snapshot(db, NAME, snapshot, cache_root=tmp_path)
    assert db.execute("SELECT count(*) FROM repository_snapshots").fetchone() == (0,)
    assert db.execute("SELECT count(*) FROM chunks").fetchone() == (0,)
