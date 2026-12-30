"""Sample data for split and group checks. No network or model weights required."""

from dataclasses import replace
import json
from pathlib import Path

import pytest

from backend.index.python_chunks import PythonChunk
from ml.data import leakage
from ml.data.audit import Split
from ml.data.groups import TrainingGroup
from ml.data.history import Case
from ml.data.negatives import Negative
from ml.data.patch_mapping import Edit, Positive
from ml.data.patches import Change
from ml.data.split import Instance


SHA = "a" * 40
ROW = Instance("Sample/App", "A", SHA)
VALID = Instance("sample/held", "v", SHA)
TRAIN = Split(3, {
    ("sample/app", "a"): {"one"}, ("sample/app", "b"): {"one"},
    ("sample/held", "v"): {"two"},
}, set())
TEST = Split(1, {("sample/test", "a"): {"one"}}, set())
CASE = Case(ROW, (Change("fix.py", None, (1,)),))


def test_repeated_text_is_separate_from_duplicate_ids() -> None:
    other = replace(ROW, instance_id="b")
    counts = leakage.audit_split((ROW, other), (VALID,), TRAIN, TEST)
    assert counts["repeated_text_extra_rows"] == 1
    assert counts["duplicate_ids"] == 0
    assert counts["test_matching_ids"] == counts["test_matching_text"] == 0


def test_overlap_counts_use_normalized_identity_and_text() -> None:
    other = replace(ROW, repo=" sample/app ", instance_id=" a ")
    test = Split(1, {("sample/app", "different"): {"one"}}, set())
    counts = leakage.audit_split((ROW, other, VALID), (VALID,), TRAIN, test)
    assert counts["duplicate_ids"] == 1
    assert counts["validation_shared_repositories"] == counts["validation_matching_ids"] == 1
    assert counts["test_shared_repositories"] == 1
    assert counts["test_matching_ids"] == 0
    assert counts["test_matching_text"] == 2


def test_missing_issue_text_stops_audit() -> None:
    missing = replace(TRAIN, missing_text={("sample/app", "a")})
    with pytest.raises(ValueError, match="ambiguous"):
        leakage.audit_split((ROW,), (VALID,), missing, TEST)


def test_pilot_blocks_overlap_before_mining(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    manifest = tmp_path / "split.json"
    manifest.write_text(json.dumps({"validation": [{
        "repo": VALID.repo, "instance_id": VALID.instance_id, "base_commit": SHA,
    }]}))
    monkeypatch.setattr(leakage, "MANIFEST", manifest)
    monkeypatch.setattr(leakage, "cached_split", lambda source: source.split)
    monkeypatch.setattr(leakage, "read_split", lambda path: TRAIN if path == "train" else TEST)
    monkeypatch.setattr(leakage, "load_pilot", lambda: (VALID,))
    monkeypatch.setattr(leakage, "cases_from_instances", lambda *args: pytest.fail("Read patches"))
    with pytest.raises(ValueError, match="Pilot overlap"):
        leakage.inspect_pilot(1)

    monkeypatch.setattr(leakage, "load_pilot", lambda: (ROW,))
    monkeypatch.setattr(leakage, "cases_from_instances", lambda *args: [Case(ROW, (), "bad diff")])
    patches = leakage.inspect_pilot()["patches"]
    assert isinstance(patches, dict)
    assert patches["excluded_issues"] == 1
    assert patches["patch_errors"] == {"bad diff": 1}


def group() -> TrainingGroup:
    """Use seven windows from one untouched path to exercise valid reuse."""
    chunk = PythonChunk("fix.py", SHA, "window-0", 1, 1, "old")
    positive = Positive(chunk, (Edit(1, 1, "<module>", 1),))
    negatives = tuple(
        Negative(PythonChunk("other.py", SHA, f"w{i}", i, i, f"value{i}"), i, 8.0 - i)
        for i in range(1, 8)
    )
    return TrainingGroup(ROW, "issue", positive, negatives)


def test_group_identity_and_duplicate_positive() -> None:
    g = group()
    leakage.check_groups(CASE, "issue", (g,))
    with pytest.raises(ValueError, match="Duplicate"):
        leakage.check_groups(CASE, "issue", (g, g))
    with pytest.raises(ValueError, match="issue text"):
        leakage.check_groups(CASE, "issue", (replace(g, issue="issue plus hints"),))


@pytest.mark.parametrize("score", [0.0, float("nan"), float("inf"), 9.0])
def test_invalid_bm25_evidence(score: float) -> None:
    g = group()
    bad = replace(g.negatives[-1], score=score)
    with pytest.raises(ValueError, match="BM25"):
        leakage.check_groups(CASE, "issue", (replace(g, negatives=(*g.negatives[:-1], bad)),))


def test_modified_negative_and_leaked_label(monkeypatch: pytest.MonkeyPatch) -> None:
    changed = Case(ROW, (*CASE.changes, Change("other.py", None)))
    with pytest.raises(ValueError, match="Modified file"):
        leakage.check_groups(changed, "issue", (group(),))
    monkeypatch.setattr(TrainingGroup, "pairs", lambda self: tuple(
        (self.issue, f"label={i == 0} {c.content}") for i, c in enumerate(self.chunks)
    ))
    with pytest.raises(ValueError, match="model inputs"):
        leakage.check_groups(CASE, "issue", (group(),))
