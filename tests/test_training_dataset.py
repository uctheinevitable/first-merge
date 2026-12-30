"""Sample data for the offline handoff from pilot review to training."""

from hashlib import sha256
import json
from pathlib import Path

import duckdb
import pytest

from backend.index.python_chunks import PythonChunk
from ml.data import training_analysis as audit
from ml.data.history import Case
from ml.data.negatives import Negative
from ml.data.patches import Change
from ml.data.patch_mapping import Edit, Positive
from ml.data.split import Instance
from ml.data.training_store import Outcome, encode, save
from ml.train import dataset


@pytest.fixture
def selection(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """Keep the real checkpoint reader and selection algorithm on a tiny pilot."""
    commit = "a" * 40
    pilot = tmp_path / "pilot.json"
    pilot.write_bytes(b"[]")
    train = tmp_path / "train.parquet"
    plan = tmp_path / "selection.json"
    cases = []
    negatives = tuple(
        Negative(PythonChunk("other.py", commit, str(n), n, n, f"code {n}"), n, 8.0 - n)
        for n in range(1, 8)
    )
    with duckdb.connect(":memory:") as db:
        db.execute("CREATE TABLE issues(repo VARCHAR, instance_id VARCHAR, "
                   "base_commit VARCHAR, problem_statement VARCHAR)")
        # The first positive at position two repeats position one exactly.
        for i, texts in enumerate([("old",), ("old", "second"), ("third",)], 1):
            instance = Instance("sample/repo", f"issue-{i}", commit)
            case = Case(instance, (Change("fix.py", None, (1, 2)),))
            cases.append(case)
            issue = "Sample data" if i < 3 else "Sample data B"
            db.execute("INSERT INTO issues VALUES (?, ?, ?, ?)",
                       [instance.repo, instance.instance_id, commit, issue])
            positives = tuple(
                Positive(PythonChunk("fix.py", commit, str(n), n, n, text),
                         (Edit(n, n, "<module>", 1),))
                for n, text in enumerate(texts, 1)
            )
            save(tmp_path / f"{i:04d}.json", sha256(pilot.read_bytes()).hexdigest(),
                 i, case, Outcome(issue=issue, positives=positives, negatives=negatives), 1.0)
        db.table("issues").write_parquet(str(train))

    monkeypatch.setattr(audit, "ROOT", tmp_path)
    monkeypatch.setattr(audit, "PILOT", pilot)
    monkeypatch.setattr(audit, "audited_cases", lambda: (train, cases, {}))
    monkeypatch.setattr(dataset, "PLAN", plan)
    plan.write_bytes(audit.review()[1])
    return plan


def test_verified_inputs_and_weights(selection: Path) -> None:
    pilot = dataset.load_pilot()
    assert pilot.selection_sha256 == sha256(selection.read_bytes()).hexdigest()
    assert pilot.dataset_sha256 == json.loads(selection.read_bytes())["dataset_sha256"]
    assert [(g.position, g.positive_index) for g in pilot.groups] == [(1, 0), (2, 1), (3, 0)]
    assert [g.weight for g in pilot.groups] == [0.75, 0.75, 1.5]
    assert pilot.summary()["mean_weight"] == 1.0
    assert pilot.summary()["pair_slots"] == 24
    group = pilot.groups[1]
    assert group.target == 0
    assert group.pairs == (
        ("Sample data", "fix.py\nsecond"),
        *(("Sample data", f"other.py\ncode {i}") for i in range(1, 8)),
    )


@pytest.mark.parametrize("field", ["dataset_sha256", "weight", "positive_index", "order"])
def test_reject_edited_selection(selection: Path, field: str) -> None:
    plan = json.loads(selection.read_bytes())
    if field == "dataset_sha256":
        plan[field] = "0" * 64
    elif field == "order":
        plan["groups"].reverse()
    else:
        plan["groups"][1][field] = 0
    selection.write_bytes(encode(plan) + b"\n")
    with pytest.raises(ValueError, match="Selection differs"):
        dataset.load_pilot()


def test_reject_corrupt_checkpoint(selection: Path) -> None:
    path = selection.parent / "0002.json"
    record = json.loads(path.read_bytes())
    record["record"]["issue"] = "Changed"
    path.write_bytes(encode(record))
    with pytest.raises(ValueError, match="checksum"):
        dataset.load_pilot()
