"""Sample data for fixed-window briefs. No network requests or model downloads."""

from pathlib import Path
from unittest.mock import Mock
from uuid import UUID
from zipfile import ZipFile

import psycopg
import pytest

from backend.brief import search
from backend.brief.first import Brief, build_brief, cite
from backend.index.fixed_chunks import FixedChunks, VERSION
from backend.index.pipeline import cached_source, index_snapshot
from backend.retrieve.bm25 import Match
from database.queries import indexing
from database.queries.retrieval import Issue, Location


@pytest.mark.parametrize("score, warned", [(2 / 71, True), (2 / 70, False), (2 / 69, False)])
def test_confidence_boundary(score: float, warned: bool) -> None:
    """Only the first hybrid code citation determines the notice."""
    issue = Issue("demo/project", "a" * 40, 7, "parse", "config")
    first = cite(issue, Match(UUID(int=1), score, Location("a.py", None, 1, 1), "a = 1"), set())
    other = cite(issue, Match(UUID(int=2), 1 / 61, Location("b.py", None, 1, 1), "b = 2"), set())
    brief = Brief(issue, (first, other), (), method="Hybrid")
    assert bool(brief.confidence_warning) == warned
    assert not Brief(issue, (), (other,), method="Hybrid").confidence_warning
    assert not Brief(issue, (first,), (), method="BM25").confidence_warning


@pytest.fixture
def snapshot(db: psycopg.Connection) -> int:
    sid = indexing.begin_snapshot(db, 42, "demo/project", "a" * 40)
    db.execute("""
        INSERT INTO issues (github_id, repository_id, number, title, body, state,
                            labels, assignees, created_at, updated_at)
        VALUES (1, 42, 7, 'parse', 'config', 'open', '{}', '{}', now(), now())
    """)
    return sid


def test_offline_reindex_and_fallback(
    db: psycopg.Connection, snapshot: int, tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    with pytest.raises(ValueError, match="Cached ZIP missing"):
        cached_source(db, snapshot, root=tmp_path)
    archive = tmp_path / "42" / ("a" * 40 + ".zip")
    archive.parent.mkdir()
    with ZipFile(archive, "w") as output:
        output.writestr("project-" + "a" * 40 + "/main.py", "config = 1\ndef parse(): pass\n")
        output.writestr("project-" + "a" * 40 + "/README.md", "# Config\nHelp\n")
    name, source = cached_source(db, snapshot, root=tmp_path)
    cache = tmp_path / "chunks"
    assert index_snapshot(db, name, source, cache_root=cache).snapshot_id == snapshot
    model = Mock(side_effect=OSError("private path"))
    monkeypatch.setattr(search, "_semantic", model)
    old = build_brief(db, snapshot, 7, root=tmp_path / "bm25")
    assert f"--cached-id {snapshot}" in old.notice and old.method == "BM25"
    model.assert_not_called()

    tokenizer = Mock(side_effect=lambda text, **kwargs: {"offset_mapping": [(0, len(text))]})
    result = index_snapshot(db, name, source, cache_root=cache, fixed=FixedChunks(tokenizer))
    assert result.snapshot_id == snapshot and result.unchanged == 1
    brief = build_brief(db, snapshot, 7, root=tmp_path / "bm25")
    model.assert_called_once()
    assert brief.method == "BM25" and "unavailable" in brief.notice
    assert not brief.confidence_warning
    assert "private path" not in brief.notice
    assert brief.code[0].url.endswith("/main.py#L1-L2")
    assert brief.code[0].title == "main.py"
    assert brief.docs[0].url.endswith("/README.md?plain=1#L1-L2")


def test_top_five_files_preserve_first_hit_and_semantic_only_matches(
    db: psycopg.Connection, snapshot: int, tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    keys = [UUID(int=i) for i in range(1, 8)]
    for i in range(6):
        file_id = indexing.save_file(db, snapshot, f"file{i}.py", "b" * 64, VERSION)
        db.execute(indexing.INSERT_CODE, (file_id, keys[i], "window-0-10", 1, 1,
                                         "c" * 64, "value = 1"))
        if i == 0:
            db.execute(indexing.INSERT_CODE, (file_id, keys[6], "window-9-20", 3, 3,
                                             "d" * 64, "value = 2"))
    order = [keys[6], *keys[:6]]
    model = Mock(return_value=(order, 13))
    monkeypatch.setattr(search, "_semantic", model)
    brief = build_brief(db, snapshot, 7, root=tmp_path)
    assert model.call_args.args[1] == "parse\nconfig"
    assert brief.method == "Hybrid" and brief.omitted == 13
    assert brief.confidence_warning
    assert [item.title for item in brief.code] == [f"file{i}.py" for i in range(5)]
    assert brief.code[0].url.endswith("/file0.py#L3")
    assert brief.code[0].reason == "Semantic rank 1" and not brief.code[0].keywords
    assert brief.code[-1].reason == "Semantic rank 6"


def test_supplemental_evidence_outside_top_five(
    db: psycopg.Connection, snapshot: int, tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Sample data. A separate test suggestion must leave all five code slots intact."""
    for i in range(6):
        path = f"src/module{i}.py" if i < 5 else "tests/test_parse.py"
        file_id = indexing.save_file(db, snapshot, path, "b" * 64, VERSION)
        db.execute(indexing.INSERT_CODE, (file_id, UUID(int=i + 1), "window-0-1", 1, 1,
                                         "c" * 64, "pass"))
    guide = indexing.save_file(db, snapshot, "CONTRIBUTING.md", "a" * 64, "docs")
    db.execute(indexing.INSERT_DOCS, (guide, UUID(int=7), "Testing", 3, 4,
                                     "d" * 64, "# Testing\npytest -q"))
    semantic = [UUID(int=i) for i in range(1, 6)]
    monkeypatch.setattr(search, "_semantic", Mock(return_value=(semantic, 0)))
    monkeypatch.setattr(search, "rank", Mock(return_value=[]))
    brief = build_brief(db, snapshot, 7, root=tmp_path)
    assert len(brief.code) == 5 and not brief.docs
    assert [item.match.location.path for item in brief.tests] == ["tests/test_parse.py"]
    assert brief.runner and brief.runner.url.endswith("CONTRIBUTING.md?plain=1#L4")
    assert brief.resolve([brief.tests[0].evidence_id, brief.runner.evidence_id]) == (
        brief.tests[0], brief.runner,
    )


def test_changed_issue_cannot_publish_stale_matches(
    db: psycopg.Connection, snapshot: int, tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    file_id = indexing.save_file(db, snapshot, "main.py", "b" * 64, VERSION)
    db.execute(indexing.INSERT_CODE, (file_id, UUID(int=1), "window-0-10", 1, 1,
                                     "c" * 64, "config = 1"))

    def change(*args: object) -> tuple[list[UUID], int]:
        db.execute("UPDATE issues SET title = 'Updated' WHERE github_id = 1")
        return [UUID(int=1)], 0

    monkeypatch.setattr(search, "_semantic", change)
    with pytest.raises(ValueError, match="changed"):
        build_brief(db, snapshot, 7, root=tmp_path)
