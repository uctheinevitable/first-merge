"""Sample data for commit-pinned citations and numbered previews."""

from dataclasses import replace
from uuid import UUID

import pytest

from backend.brief.first import Brief, cite
from backend.retrieve.bm25 import Match
from database.queries.retrieval import Issue, Location


ISSUE = Issue("demo/project", "a" * 40, 7, "parse config", "")
CODE = Match(UUID(int=1), 1.0, Location("src/config.py", "parse", 3, 3), "parse()")
DOC = Match(UUID(int=2), 0.5, Location("docs/config.md", None, 6, 6), "# Config")


def test_preview_centers_on_strongest_line() -> None:
    loc = Location("src/a #1.py", "parse", 11, 17)
    content = "parse\r\nb\r\nc\r\nd\r\nparseConfig\r\nf\r\ng\r\n"
    item = cite(ISSUE, Match(UUID(int=1), 1.0, loc, content), {"parse", "config"})
    assert item.url == f"https://github.com/demo/project/blob/{ISSUE.commit_sha}/src/a%20%231.py#L11-L17"
    assert item.keywords == ("config", "parse")
    assert item.preview_start == 13
    assert item.preview == ("c", "d", "parseConfig", "f", "g")


@pytest.mark.parametrize("suffix", ["md", "rst"])
def test_single_line_document_path_match(suffix: str) -> None:
    loc = Location(f"docs/config.{suffix}", None, 4, 4)
    item = cite(ISSUE, Match(UUID(int=1), 1.0, loc, "Intro"), {"config"})
    assert item.url.endswith(f"/docs/config.{suffix}?plain=1#L4")
    assert item.keywords == ("config",)
    assert item.preview_start == 4 and item.preview == ("Intro",)


def test_reject_inconsistent_range() -> None:
    loc = Location("demo.py", "demo", 3, 7)
    with pytest.raises(ValueError, match="citation range"):
        cite(ISSUE, Match(UUID(int=1), 1.0, loc, "pass\n"), {"pass"})


def test_resolve_selected_sources_in_claim_order() -> None:
    code, doc = cite(ISSUE, CODE, set()), cite(ISSUE, DOC, set())
    brief = Brief(ISSUE, (code,), (doc,))
    assert brief.resolve([doc.evidence_id, code.evidence_id]) == (doc, code)
    rescored = cite(ISSUE, replace(CODE, score=0.2), {"parse"})
    assert rescored.evidence_id == code.evidence_id
    with pytest.raises(ValueError, match="Duplicate"):
        Brief(ISSUE, (code, code), ())


@pytest.mark.parametrize("other", [
    replace(ISSUE, commit_sha="b" * 40),
    replace(ISSUE, repository="demo/fork"),
    replace(ISSUE, number=8),
])
def test_chunk_uuid_alone_cannot_authorize_a_reference(other: Issue) -> None:
    current = cite(ISSUE, CODE, set())
    stale = cite(other, CODE, set())
    with pytest.raises(ValueError, match="does not belong"):
        Brief(ISSUE, (stale,), ())
    with pytest.raises(ValueError, match="Unknown"):
        Brief(ISSUE, (current,), ()).resolve([current.evidence_id, stale.evidence_id])


@pytest.mark.parametrize("bad", [None, [], "E-1", [1], [{}], ["src/config.py#L3"]])
def test_reject_malformed_or_invented_references(bad: object) -> None:
    brief = Brief(ISSUE, (cite(ISSUE, CODE, set()),), ())
    with pytest.raises(ValueError):
        brief.resolve(bad)


def test_unselected_source_and_modified_url_are_rejected() -> None:
    code = cite(ISSUE, CODE, set())
    with pytest.raises(ValueError, match="Unknown"):
        Brief(ISSUE, (code,), ()).resolve([cite(ISSUE, DOC, set()).evidence_id])
    with pytest.raises(ValueError, match="does not belong"):
        Brief(ISSUE, (replace(code, url=code.url + "0"),), ())


@pytest.mark.parametrize("path", ["", "/a.py", "../a.py", "a/./b", "a//b", "a\\b", "a\nb"])
def test_reject_unsafe_source_paths(path: str) -> None:
    with pytest.raises(ValueError, match="citation path"):
        cite(ISSUE, replace(CODE, location=replace(CODE.location, path=path)), set())


def test_reject_invalid_source_coordinates() -> None:
    with pytest.raises(ValueError, match="citation repository"):
        cite(replace(ISSUE, repository="demo/.."), CODE, set())
    with pytest.raises(ValueError, match="citation commit"):
        cite(replace(ISSUE, commit_sha="main"), CODE, set())
    for start, end in [(0, 0), (4, 3)]:
        with pytest.raises(ValueError, match="citation range"):
            cite(ISSUE, replace(CODE, location=Location("a.py", None, start, end)), set())
