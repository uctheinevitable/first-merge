"""Sample data for group construction without GitHub, model weights or a database."""

from collections import Counter
from dataclasses import replace

import pytest

from backend.index.python_chunks import PythonChunk
from ml.data import inspect_groups
from ml.data.groups import build_groups
from ml.data.history import Case
from ml.data.negatives import MiningResult, Negative
from ml.data.patch_mapping import Edit, MappingResult, Positive
from ml.data.patches import Change
from ml.data.split import Instance


SHA = "a" * 40
ISSUE = "Sample data " + "long issue " * 50
CASE = Case(Instance("sample/project", "sample-1", SHA), (
    Change("fix.py", None, (1, 9)), Change("renamed.py", None),
))


def positive(line: int) -> Positive:
    """Use separate locations in one modified file."""
    chunk = PythonChunk("fix.py", SHA, f"window-{line}", line, line, f"value = {line}")
    return Positive(chunk, (Edit(line, line, "<module>", 1),))


def mined() -> MiningResult:
    """Several distinct windows from one untouched path are valid competitors."""
    negatives = tuple(
        Negative(PythonChunk("other.py", SHA, f"window-{i}", i, i, f"other = {i}"), i, 10.0 - i)
        for i in range(1, 8)
    )
    mapping = MappingResult((positive(1), positive(9)), Counter(), 0)
    return MiningResult(mapping, negatives, 9, (), 0, 0)


def test_group_per_positive_with_full_unlabelled_inputs() -> None:
    result = mined()
    groups = build_groups(CASE, ISSUE, result)
    assert groups == build_groups(CASE, ISSUE, result)
    first, second = groups
    assert first.negatives == second.negatives == result.negatives
    assert first.pairs()[1:] == second.pairs()[1:]
    for group, line in zip(groups, (1, 9), strict=True):
        assert group.instance == CASE.instance
        assert group.target == 0
        assert group.pairs() == (
            (ISSUE, f"fix.py\nvalue = {line}"),
            *((ISSUE, f"other.py\nother = {i}") for i in range(1, 8)),
        )


def test_incomplete_issues_produce_no_groups() -> None:
    result = mined()
    short = replace(result, negatives=result.negatives[:-1])
    empty = replace(result, mapping=MappingResult((), Counter(), 0))
    assert build_groups(CASE, ISSUE, short) == ()
    assert build_groups(CASE, ISSUE, empty) == ()


@pytest.mark.parametrize(("field", "value", "message"), [
    ("commit_sha", "b" * 40, "another commit"),
    ("path", "renamed.py", "modified file"),
    ("symbol", "window-2", "Duplicate training window"),
    ("content", "value = 9", "duplicates training content"),
    ("content", "other = 2", "duplicates training content"),
])
def test_invalid_negative_blocks_all_groups(field: str, value: str, message: str) -> None:
    result = mined()
    first, *rest = result.negatives
    bad = replace(first, chunk=replace(first.chunk, **{field: value}))
    with pytest.raises(ValueError, match=message):
        build_groups(CASE, ISSUE, replace(result, negatives=(bad, *rest)))


def test_later_positive_must_contain_its_edit() -> None:
    result = mined()
    bad = replace(positive(9), edits=positive(1).edits)
    mapping = replace(result.mapping, positives=(positive(1), bad))
    with pytest.raises(ValueError, match="edit evidence"):
        build_groups(CASE, ISSUE, replace(result, mapping=mapping))


def test_preview_counts_and_labels(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(inspect_groups, "mine_position", lambda index: (CASE, ISSUE, mined()))
    report = inspect_groups.inspect_position(8)
    assert report["group_count"] == 2
    assert report["pair_count"] == 16
    assert report["reason"] is None
    groups = report["groups"]
    assert isinstance(groups, list)
    for group in groups:
        assert [p["label"] for p in group["pairs"]] == [1] + [0] * 7


def test_patch_exclusion_remains_visible(monkeypatch: pytest.MonkeyPatch) -> None:
    case = Case(CASE.instance, (), "Unsupported patch")
    monkeypatch.setattr(inspect_groups, "mine_position", lambda index: (case, "", None))
    report = inspect_groups.inspect_position(8)
    assert report["reason"] == case.error
    assert report["groups"] == []
    assert report["pair_count"] == 0
