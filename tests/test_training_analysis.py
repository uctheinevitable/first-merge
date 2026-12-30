"""Sample data for pilot acceptance and training selection. No network or GPU."""

from dataclasses import asdict
from pathlib import Path

import pytest

from backend.index.python_chunks import PythonChunk
from ml.data.history import Case
from ml.data.negatives import Negative
from ml.data.patches import Change
from ml.data.patch_mapping import Edit, Positive
from ml.data.split import Instance
from ml.data.training_analysis import Observation, analyze, observe
from ml.data.training_store import Outcome, Progress, save


SHA = "a" * 40
ROW = Instance("sample/repo", "issue-1", SHA)
CASE = Case(ROW, (Change("fix.py", None, (1,)),))


def sample(i: int, text: str, *groups: str, repo: str = "sample/repo") -> Observation:
    return Observation(i, Instance(repo, f"issue-{i}", SHA), None, text, groups)


def test_earliest_exact_copy_and_original_offsets_survive_reordering() -> None:
    rows = [sample(1, "a", "g1", "g2"), sample(2, "a", "g1", "g3"), sample(3, "b", "g4")]
    report, plan = analyze(rows)
    assert analyze(rows[::-1]) == (report, plan)
    assert report["duplicate_groups"] == [{"kept": 1, "skipped": 2, "groups": 1}]
    assert report["repeated_text_positions"] == [[1, 2]]
    assert [(g["position"], g["positive_index"]) for g in plan] == [(1, 0), (1, 1), (2, 1), (3, 0)]
    assert sum(g["weight"] for g in plan[:3]) == pytest.approx(plan[3]["weight"])
    assert sum(g["weight"] for g in plan) == pytest.approx(len(plan))


def test_same_prose_in_different_projects_has_separate_weight() -> None:
    report, plan = analyze([sample(1, "text", "x", "y"), sample(2, "text", "z", repo="sample/b")])
    assert report["selection"]["repo_text_keys"] == 2
    assert plan[0]["weight"] * 2 == plan[2]["weight"]


def test_exclusions_remain_visible_but_do_not_lower_median() -> None:
    excluded = Observation(2, Instance("sample/b", "b", SHA), "snapshot_limit", "", ())
    report, plan = analyze([sample(1, "a", "x", "y"), excluded, sample(3, "b", "z")])
    assert report["repositories"]["sample/b"] == {
        "pilot": 1, "accepted": 0, "snapshot_limit": 1, "groups": 0, "selected": 0,
    }
    stats = report["groups_per_accepted_issue"]
    assert stats["median"] == 1.5 and stats["p95"] == 2
    assert report["selection"]["pair_slots"] == len(plan) * 8
    with pytest.raises(ValueError, match="No eligible"):
        analyze([excluded])


def test_read_and_recheck_saved_groups(tmp_path: Path) -> None:
    positive = Positive(PythonChunk("fix.py", SHA, "w", 1, 1, "old"), (Edit(1, 1, "<module>", 1),))
    negatives = tuple(
        Negative(PythonChunk("other.py", SHA, str(i), i, i, f"code {i}"), i, 8.0 - i)
        for i in range(1, 8)
    )
    outcome = Outcome(issue="Sample data", positives=(positive,), negatives=negatives)
    path = tmp_path / "0001.json"
    save(path, "pilot", 1, CASE, outcome, 2.0)
    row = Progress().read(path, "pilot", 1, CASE)
    first = observe(1, CASE, row, "Sample data")
    assert len(first.fingerprints) == 1
    assert observe(1, CASE, asdict(outcome), "Sample data") == first
    with pytest.raises(ValueError, match="issue text"):
        observe(1, CASE, row, "Changed statement")
    row["negatives"][0]["chunk"]["path"] = "fix.py"
    with pytest.raises(ValueError, match="Modified file"):
        observe(1, CASE, row, "Sample data")
