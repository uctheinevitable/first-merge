"""Sample data for ranking and repository isolation."""

from pathlib import Path
from uuid import UUID

import bm25s
import psycopg
import pytest

from backend.brief.first import build_brief
from backend.index.bm25 import SearchIndex
from backend.retrieve.bm25 import rank, retrieve_issue
from database.queries import indexing, retrieval


def test_top_five_breaks_ties_by_id() -> None:
    ids = tuple(UUID(int=i) for i in range(7, 0, -1))
    model = bm25s.BM25()
    model.index([["parse", "parse"]] + [["parse", "file"] for _ in range(6)],
                show_progress=False)
    hits = rank(SearchIndex(ids, model, False), ["parse"])
    assert [key.int for key, _ in hits] == [7, 1, 2, 3, 4]
    assert hits[0][1] > hits[1][1] > 0


def test_empty_collection() -> None:
    assert rank(SearchIndex((), None, False), ["parse"]) == []


@pytest.fixture
def snapshot(db: psycopg.Connection) -> int:
    sid = indexing.begin_snapshot(db, 42, "demo/project", "a" * 40)
    indexing.begin_snapshot(db, 43, "demo/other", "b" * 40)
    db.execute("""
        INSERT INTO issues (github_id, repository_id, number, title, body, state,
                            labels, assignees, created_at, updated_at)
        VALUES (1, 42, 7, 'parse_config', 'Installation', 'open', '{}', '{}', now(), now()),
               (2, 43, 7, 'unrelated', NULL, 'open', '{}', '{}', now(), now()),
               (3, 42, 8, 'parse', NULL, 'closed', '{}', '{}', now(), now()),
               (4, 43, 9, 'parse', NULL, 'open', '{}', '{}', now(), now())
    """)
    code = indexing.save_file(db, sid, "src/main.py", "c" * 64, "v1")
    docs = indexing.save_file(db, sid, "README.md", "d" * 64, "v1")
    db.execute(indexing.INSERT_CODE, (code, UUID(int=1), "parseConfig", 3, 4,
                                     "e" * 64, "def parseConfig():\n    pass"))
    db.execute(indexing.INSERT_DOCS, (docs, UUID(int=2), "Installation", 1, 1,
                                     "f" * 64, "# Installation"))
    return sid


def test_title_and_body_rank_separately_by_collection(
    db: psycopg.Connection, snapshot: int, tmp_path: Path
) -> None:
    assert retrieval.list_issues(db, snapshot) == [(7, "parse_config")]
    results = retrieve_issue(db, snapshot, 7, root=tmp_path)
    code, = results["code"]
    doc, = results["docs"]
    assert code.location == retrieval.Location("src/main.py", "parseConfig", 3, 4)
    assert doc.location == retrieval.Location("README.md", "Installation", 1, 1)
    assert code.score > 0 and doc.score > 0
    assert retrieve_issue(db, snapshot, 7, root=tmp_path) == results


def test_brief_uses_snapshot_sources(
    db: psycopg.Connection, snapshot: int, tmp_path: Path
) -> None:
    brief = build_brief(db, snapshot, 7, root=tmp_path)
    base = "https://github.com/demo/project/blob/" + "a" * 40
    code, = brief.code
    doc, = brief.docs
    assert code.url == base + "/src/main.py#L3-L4"
    assert code.preview == ("def parseConfig():", "    pass")
    assert code.keywords == ("config", "parse")
    assert doc.url == base + "/README.md?plain=1#L1"
    assert doc.keywords == ("installation",)


@pytest.mark.parametrize("title", ["xyzzy", "?!"])
def test_no_matches_with_null_body(
    db: psycopg.Connection, snapshot: int, tmp_path: Path, title: str
) -> None:
    db.execute("UPDATE issues SET title = %s, body = NULL WHERE github_id = 1", (title,))
    assert retrieve_issue(db, snapshot, 7, root=tmp_path) == {"code": [], "docs": []}


@pytest.mark.parametrize("number", [8, 9])
def test_reject_closed_or_foreign_issue(
    db: psycopg.Connection, snapshot: int, tmp_path: Path, number: int
) -> None:
    with pytest.raises(ValueError, match="No cached open issue"):
        retrieve_issue(db, snapshot, number, root=tmp_path)
