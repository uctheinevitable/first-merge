"""Sample data. Use rollback-only PostgreSQL and temporary local caches."""

from pathlib import Path
from zipfile import ZipFile

import psycopg
import pytest

from backend.index import bm25
from backend.index.pipeline import index_snapshot
from backend.ingest.snapshot import Snapshot
from database.queries.indexing import begin_snapshot


def store(db: psycopg.Connection, folder: Path, sha: str, source: bytes) -> int:
    archive = folder / f"{sha}.zip"
    with ZipFile(archive, "w") as output:
        output.writestr(f"project-{sha}/parser.py", source)
        output.writestr(f"project-{sha}/README.md", b"# Installation\nRun setup.\n")
    snapshot = Snapshot(42, sha, archive, True)
    return index_snapshot(db, "demo/project", snapshot, cache_root=folder).snapshot_id


def test_positions_survive_reload(db: psycopg.Connection, tmp_path: Path) -> None:
    snapshot_id = store(
        db, tmp_path, "a" * 40, b"def parseConfig(): pass\n\ndef save_file(): pass\n"
    )
    row = db.execute("""
        SELECT chunk_id FROM chunks JOIN files ON files.id = chunks.file_id
        WHERE snapshot_id = %s AND symbol = 'parseConfig'
    """, (snapshot_id,)).fetchone()
    assert row is not None
    for cached in (False, True):
        indexes = bm25.build_indexes(db, snapshot_id, root=tmp_path)
        code, docs = indexes["code"], indexes["docs"]
        assert code.cached is cached and docs.cached is cached
        assert len(code.chunk_ids) == 2 and len(docs.chunk_ids) == 1
        assert code.model is not None and docs.model is not None
        scores = code.model.get_scores(["config"])
        assert scores.max() > 0
        assert code.chunk_ids[int(scores.argmax())] == row[0]
        assert docs.model.get_scores(["installation"])[0] > 0
        assert not docs.model.get_scores(["config"]).any()
        assert not code.model.get_scores(["installation"]).any()


def test_only_changed_collection_rebuilds(db: psycopg.Connection, tmp_path: Path) -> None:
    first = store(db, tmp_path, "a" * 40, b"def old(): pass\n")
    second = store(db, tmp_path, "b" * 40, b"def new(): pass\n")
    before = bm25.build_indexes(db, first, root=tmp_path)
    after = bm25.build_indexes(db, second, root=tmp_path)
    assert before["code"].chunk_ids != after["code"].chunk_ids
    assert not after["code"].cached
    assert after["docs"].cached
    assert after["code"].model is not None
    assert not after["code"].model.get_scores(["old"]).any()


def test_version_change_rebuilds(
    db: psycopg.Connection, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    snapshot_id = store(db, tmp_path, "a" * 40, b"def demo(): pass\n")
    bm25.build_indexes(db, snapshot_id, root=tmp_path)
    monkeypatch.setattr(bm25, "INDEX_VERSION", "changed")
    indexes = bm25.build_indexes(db, snapshot_id, root=tmp_path)
    assert not any(index.cached for index in indexes.values())


def test_empty_snapshot(db: psycopg.Connection, tmp_path: Path) -> None:
    snapshot_id = begin_snapshot(db, 42, "demo/project", "a" * 40)
    indexes = bm25.build_indexes(db, snapshot_id, root=tmp_path)
    assert set(indexes) == {"code", "docs"}
    for index in indexes.values():
        assert index.model is None and index.chunk_ids == ()


def test_unknown_snapshot(db: psycopg.Connection, tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="Unknown snapshot"):
        bm25.build_indexes(db, -1, root=tmp_path)
