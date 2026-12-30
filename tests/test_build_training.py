"""Sample data for offline generation, interruption and checkpoint integrity."""

from collections import Counter
from pathlib import Path
from zipfile import ZipFile

import pytest

from backend.index.python_chunks import PythonChunk
from backend.ingest.github import GitHubError, RateLimited
from backend.ingest.snapshot import Snapshot, SnapshotTooLarge
from ml.data import build_training as builder
from ml.data.history import Case
from ml.data.negatives import MiningResult, Negative
from ml.data.patch_mapping import Edit, MappingResult, Positive
from ml.data.patches import Change
from ml.data.split import Instance
from ml.data.training_store import Outcome


SHA = "a" * 40
CASES = [
    Case(Instance("sample/app", str(i), SHA), (Change("fix.py", None, (1,)),))
    for i in range(3)
]


def excluded(case: Case) -> Outcome:
    return Outcome("no_mappable_edits")


def test_limit_and_status_never_repeat_completed_work(tmp_path: Path) -> None:
    def unexpected(case: Case) -> Outcome:
        pytest.fail("Unexpected snapshot request")

    first = builder.run(CASES, "pilot", excluded, root=tmp_path, limit=1)
    assert first["pending"] == 2 and first["dataset_sha256"] is None
    assert builder.run(CASES, "pilot", unexpected, root=tmp_path, limit=0) == first
    finished = builder.run(CASES, "pilot", excluded, root=tmp_path)
    assert finished["exclusions"] == {"no_mappable_edits": 3}
    assert builder.run(CASES, "pilot", unexpected, root=tmp_path) == finished


def test_resume_hole_preserves_frozen_order(tmp_path: Path) -> None:
    def transient(case: Case) -> Outcome:
        if case == CASES[0]:
            raise GitHubError("temporary outage")
        return excluded(case)

    partial = builder.run(CASES, "pilot", transient, root=tmp_path)
    assert partial["completed"] == 2 and partial["retry_pending"] == {1: "temporary outage"}
    resumed = builder.run(CASES, "pilot", excluded, root=tmp_path)
    fresh = builder.run(CASES, "pilot", excluded, root=tmp_path / "fresh")
    assert resumed["dataset_sha256"] == fresh["dataset_sha256"]
    assert resumed["dataset_sha256"] is not None


def test_rate_limit_stops_without_excluding_position(tmp_path: Path) -> None:
    def limited(case: Case) -> Outcome:
        assert case == CASES[0]
        raise RateLimited(300)

    report = builder.run(CASES, "pilot", limited, root=tmp_path)
    assert report["pending"] == 3 and report["exclusions"] == {}
    assert not list(tmp_path.glob("*.json"))


def test_interrupt_keeps_only_completed_records(tmp_path: Path) -> None:
    def interrupt(case: Case) -> Outcome:
        if case == CASES[1]:
            raise KeyboardInterrupt
        return excluded(case)

    with pytest.raises(KeyboardInterrupt):
        builder.run(CASES, "pilot", interrupt, root=tmp_path)
    assert [p.name for p in tmp_path.glob("*.json")] == ["0001.json"]


def test_manifest_change_or_corruption_fails_closed(tmp_path: Path) -> None:
    builder.run(CASES, "pilot", excluded, root=tmp_path, limit=1)
    with pytest.raises(ValueError, match="checkpoint"):
        builder.run(CASES, "different", excluded, root=tmp_path)
    path = tmp_path / "0001.json"
    path.write_bytes(path.read_bytes().replace(b"no_mappable_edits", b"other"))
    with pytest.raises(ValueError, match="checksum"):
        builder.run(CASES, "pilot", excluded, root=tmp_path)
    assert not (tmp_path / "0002.json").exists()


def test_patch_and_size_exclusions(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    def too_large(row: Instance) -> Snapshot:
        raise SnapshotTooLarge("size limit")

    monkeypatch.setattr(builder, "load_snapshot", too_large)
    row = CASES[0].instance
    assert builder.process(tmp_path, Case(row, (), "bad diff")).reason == "patch_error"
    assert builder.process(tmp_path, Case(row, ())).reason == "no_python_target"
    assert builder.process(tmp_path, CASES[0]).reason == "snapshot_limit"


def test_accepted_groups_are_checked_and_stored_once(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    snapshot = Snapshot(42, SHA, tmp_path / "sample.zip", True)
    with ZipFile(snapshot.archive, "w") as archive:
        archive.writestr(f"sample-{SHA}/fix.py", "old")
    monkeypatch.setattr(builder, "load_snapshot", lambda row: snapshot)
    monkeypatch.setattr(builder, "windows", lambda: None)
    monkeypatch.setattr(builder, "issue_text", lambda path, row: "Sample data")
    positive = Positive(PythonChunk("fix.py", SHA, "w", 1, 1, "old"), (Edit(1, 1, "<module>", 1),))
    negatives = tuple(
        Negative(PythonChunk("other.py", SHA, str(i), i, i, f"code {i}"), i, 8.0 - i)
        for i in range(1, 8)
    )
    result = MiningResult(MappingResult((positive,), Counter(), 0), negatives, 8, (), 0, 0)
    monkeypatch.setattr(builder, "mine", lambda *args: result)
    report = builder.run(CASES, "pilot", lambda c: builder.process(tmp_path, c), root=tmp_path)
    assert report["accepted_issues"] == report["groups"] == 3
    assert report["pairs"] == 24
    assert report["referenced_zip_bytes"] == snapshot.archive.stat().st_size
    assert (tmp_path / "0001.json").read_bytes().count(b"Sample data") == 1
    monkeypatch.setattr(builder, "build_groups", lambda *args: ())
    with pytest.raises(ValueError, match="complete training groups"):
        builder.process(tmp_path, CASES[0])
