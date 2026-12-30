"""Sample data for offline hard-negative mining with real BM25 scores."""

from pathlib import Path
from zipfile import ZipFile

import pytest

from backend.index.fixed_chunks import FixedChunks
from backend.ingest.snapshot import Snapshot
from ml.data.history import Case
from ml.data.negatives import mine
from ml.data.patches import Change
from ml.data.split import Instance


SHA = "a" * 40
ROW = Instance("sample/project", "sample-1", SHA)
SOURCE = "refresh_token = 1\n"
CASE = Case(ROW, (
    Change("edited.py", None, (1,), original=((1, SOURCE.strip()),)),
    # A pure rename is still modified even though it has no positive lines.
    Change("old.py", None),
))


def offsets(text: str, **kwargs: bool) -> dict[str, list[tuple[int, int]]]:
    """Keep the production windowing logic independent of local model weights."""
    return {"offset_mapping": [(i, i + 1) for i in range(len(text))]}


FIXED = FixedChunks(offsets)


def archive(folder: Path, extra: dict[str, str], reverse: bool = False) -> Snapshot:
    """Build a historical ZIP with both edited and competing files."""
    files = {"edited.py": SOURCE, "old.py": "refresh_token = 2\n", **extra}
    path = folder / f"sample-{reverse}.zip"
    with ZipFile(path, "w") as output:
        for name in sorted(files, reverse=reverse):
            output.writestr(f"project-{SHA}/{name}", files[name])
    return Snapshot(42, SHA, path, True)


def test_seven_highest_distinct_hits_are_stable(tmp_path: Path) -> None:
    files = {f"other{i}.py": f"refresh_token = {i}\n" for i in range(10, 20)}
    first = mine(CASE, archive(tmp_path, files), FIXED, "refreshToken")
    second = mine(CASE, archive(tmp_path, files, True), FIXED, "refreshToken")
    assert first == second
    assert first.reason is None
    assert len(first.negatives) == len({hit.chunk.content for hit in first.negatives}) == 7
    assert all(hit.chunk.path in files and hit.score > 0 for hit in first.negatives)
    scores = [hit.score for hit in first.negatives]
    assert scores == sorted(scores, reverse=True)
    assert first.negatives[-1].rank == 7 + first.modified_hits


def test_shortfall_excludes_modified_files_and_clones(tmp_path: Path) -> None:
    snapshot = archive(tmp_path, {
        "positive_copy.py": SOURCE,
        "one.py": "refresh_token = 3\n",
        "two.py": "refresh_token = 3\n",
        "unrelated.py": "x = 4\n",
        "README.md": "refresh token",
        "invalid.py": "refresh\x00token",
    })
    result = mine(CASE, snapshot, FIXED, "refresh token")
    assert result.reason == "insufficient_negatives"
    assert result.indexed_windows == 6
    assert result.skipped_files == ("invalid.py",)
    assert result.modified_hits == result.duplicate_hits == 2
    hit, = result.negatives
    assert hit.chunk.path in {"one.py", "two.py"}


def test_search_continues_beyond_fifty_modified_hits(tmp_path: Path) -> None:
    files = {f"blocked{i}.py": "refresh = 5\n" for i in range(51)}
    case = Case(ROW, (*CASE.changes, *(Change(name, None) for name in files)))
    files["eligible.py"] = "refresh = 6\n" + "other = 0\n" * 20
    result = mine(case, archive(tmp_path, files), FIXED, "refresh")
    hit, = result.negatives
    assert hit.rank > 50
    assert hit.chunk.path == "eligible.py"


def test_no_query_terms_never_fills_with_zero_scores(tmp_path: Path) -> None:
    result = mine(CASE, archive(tmp_path, {"other.py": "x = 2"}), FIXED, "!!!")
    assert result.negatives == ()
    assert result.reason == "insufficient_negatives"


def test_unmapped_case_skips_indexing(tmp_path: Path) -> None:
    result = mine(Case(ROW, (CASE.changes[1],)), archive(tmp_path, {}), FIXED, "refresh")
    assert result.reason == "no_mappable_edits"
    assert result.indexed_windows == 0


def test_wrong_snapshot_stops_before_mining(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="Wrong historical snapshot"):
        mine(CASE, Snapshot(42, "b" * 40, tmp_path / "wrong.zip", True), FIXED, "refresh")
