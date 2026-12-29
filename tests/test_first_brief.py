"""Sample data for commit-pinned citations and numbered previews."""

from uuid import UUID

import pytest

from backend.brief.first import cite
from backend.retrieve.bm25 import Match
from database.queries.retrieval import Issue, Location


ISSUE = Issue("demo/project", "a" * 40, 7, "parse config", "")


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
