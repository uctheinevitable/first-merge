"""Sample data for patch labels. Use real fixed windows without model downloads."""

from pathlib import Path
from zipfile import ZipFile

import pytest

from backend.index.fixed_chunks import FixedChunks
from backend.ingest.snapshot import Snapshot
from ml.data.history import Case
from ml.data.inspect_mapping import inspect_case
from ml.data.patch_mapping import map_case, map_file
from ml.data.patches import Change, parse_patch
from ml.data.split import Instance


SHA = "a" * 40
ROW = Instance("sample/project", "sample-1", SHA)


def offsets(text: str, **kwargs: bool) -> dict[str, list[tuple[int, int]]]:
    """One token per character makes the overlap boundaries exact."""
    return {"offset_mapping": [(i, i + 1) for i in range(len(text))]}


FIXED = FixedChunks(offsets)


def test_nested_decorated_and_module_edits_share_one_input() -> None:
    source = (
        b"import os\nclass C:\n    @classmethod\n    def f(cls):\n"
        b"        def inner():\n            return 1\n        return inner()\n"
        b"    async def g(self):\n        return 3\n"
    )
    change = Change("a.py", None, (1, 3, 6, 7, 9), (6,))
    positive, = map_file(change, SHA, source, FIXED).positives
    assert [(e.scope, e.scope_start) for e in positive.edits] == [
        ("<module>", 1), ("C.f", 3), ("C.f.inner", 5), ("C.f", 3), ("C.g", 8),
    ]
    assert positive.chunk.content == source.decode()


def test_overlap_prefers_context_and_keeps_distant_edits() -> None:
    # Four characters per line. Windows cover 1–120, 105–224 and 209–240.
    source = b"x=1\n" * 240
    result = map_file(Change("a.py", None, (106, 119, 239)), SHA, source, FIXED)
    assert result.overlapping_edits == 2
    assert [p.chunk.start_line for p in result.positives] == [1, 105, 209]
    assert [p.edits[0].start for p in result.positives] == [106, 119, 239]


def test_insertion_needs_two_nonblank_lines_in_one_scope() -> None:
    source = b"def f():\n    x = 1\n    return x\ndef g():\n    pass\n\n"
    change = Change("a.py", None, inserted_after=(0, 2, 3, 5, 6))
    result = map_file(change, SHA, source, FIXED)
    assert result.skipped == {"ambiguous_insertion": 4}
    edit, = result.positives[0].edits
    assert (edit.start, edit.end, edit.scope) == (2, 3, "f")


def test_rename_uses_verified_original_and_rejects_stale_context(tmp_path: Path) -> None:
    patch = (
        "diff --git a/old.py b/new.py\n--- a/old.py\n+++ b/new.py\n"
        "@@ -1,2 +1 @@\n-def gone():\n-    pass\n+replacement = 1\n"
    )
    case = Case(ROW, tuple(parse_patch(patch)))
    snapshot = Snapshot(1, SHA, tmp_path / "sample.zip", True)
    with ZipFile(snapshot.archive, "w") as archive:
        archive.writestr(f"project-{SHA}/old.py", b"def gone():\r\n    pass\r\n")
    positive, = map_case(case, snapshot, FIXED).positives
    assert positive.chunk.path == "old.py"
    assert "replacement" not in positive.chunk.content
    assert [e.scope for e in positive.edits] == ["gone", "gone"]
    stale = Case(ROW, tuple(parse_patch(patch.replace("gone", "other"))))
    with pytest.raises(ValueError, match="Old text mismatch"):
        map_case(stale, snapshot, FIXED)


def test_new_files_do_not_trigger_downloads() -> None:
    report = inspect_case(Case(ROW, (Change("new.py", "new_file"),)), 1)
    assert report["issues_excluded"] == 1
    assert report["skipped"] == {"new_file": 1}
    assert report["reason"] == "no_existing_python_target"


@pytest.mark.parametrize(("change", "source", "reason"), [
    (Change("x.py", None), b"x=1", "no_line_edits"),
    (Change("x.py", None, (1,)), b"def (", "unparseable_source"),
    (Change("x.py", None, (1,)), b"  \n", "no_covering_window"),
    (Change("x.py", "new_file"), b"", "new_file"),
])
def test_uncertain_targets_are_counted(change: Change, source: bytes, reason: str) -> None:
    result = map_file(change, SHA, source, FIXED)
    assert result.positives == ()
    assert result.skipped == {reason: 1}
