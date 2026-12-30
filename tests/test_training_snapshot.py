"""Sample data for offline training snapshot checks using the real ZIP reader."""

from dataclasses import asdict
import json
from pathlib import Path
from zipfile import ZipFile

import pytest

from backend.ingest import snapshot
from backend.ingest.github import GitHubError
from ml.data import training_snapshot as training
from ml.data.split import Instance


ROW = Instance("sample/project", "sample-1", "a" * 40)


def test_frozen_pilot_must_match(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    path = tmp_path / "pilot.json"
    data = json.dumps({"candidates": [asdict(ROW)]}).encode()
    monkeypatch.setattr(training, "prepare", lambda: (data, {}))
    path.write_bytes(data)
    assert training.load_pilot(path) == (ROW,)
    path.write_bytes(b"{}")
    with pytest.raises(ValueError, match="pilot differs"):
        training.load_pilot(path)


@pytest.mark.parametrize("index", [-1, 0, 2])
def test_invalid_position_never_fetches(index: int, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(training, "fetch_snapshot", lambda *a, **kw: pytest.fail("Fetched"))
    with pytest.raises(ValueError, match="pilot position"):
        training.inspect_candidate((ROW,), index)


def test_wrong_commit_is_rejected(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    wrong = snapshot.Snapshot(1, "b" * 40, tmp_path / "wrong.zip", True)
    monkeypatch.setattr(training, "fetch_snapshot", lambda *a, **kw: wrong)
    with pytest.raises(ValueError, match="base commit"):
        training.load_snapshot(ROW)


def test_cache_reuses_zip_but_rechecks_commit(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    checks: list[tuple[str, str]] = []
    downloads: list[str] = []

    class Client:
        def snapshot_target(self, name: str, *, base_commit: str) -> tuple[int, str, str]:
            checks.append((name, base_commit))
            return 1, base_commit, name

    def download(name: str, sha: str, target: Path) -> None:
        downloads.append(sha)
        with ZipFile(target, "w") as archive:
            archive.writestr(f"project-{sha}/README.md", "Sample data")
            archive.writestr(f"project-{sha}/empty.py", "")
            archive.writestr(f"project-{sha}/code.py", b"raise RuntimeError\r\n" * 10)

    def fetch(name: str, *, base_commit: str) -> snapshot.Snapshot:
        return snapshot.fetch_snapshot(name, root=tmp_path, base_commit=base_commit)

    monkeypatch.setattr(snapshot, "GitHubClient", Client)
    monkeypatch.setattr(snapshot, "_download", download)
    monkeypatch.setattr(training, "fetch_snapshot", fetch)
    pilot = (Instance("sample/other", "other", "b" * 40), ROW)
    first = training.inspect_candidate(pilot, 2)
    second = training.inspect_candidate(pilot, 2)
    assert first["cached"] is False
    assert second == {**first, "cached": True}
    assert downloads == [ROW.base_commit]
    assert checks == [(ROW.repo, ROW.base_commit)] * 2
    assert first["python_files"] == 2
    assert first["preview"] == {
        "path": "code.py",
        "lines": [f"{n}: raise RuntimeError" for n in range(1, 9)],
    }

    # An earlier preview must not hide corruption later in a cached archive.
    with ZipFile(tmp_path / "1" / f"{ROW.base_commit}.zip", "a") as archive:
        archive.writestr("wrong-root/other.py", "Sample data")
    with pytest.raises(GitHubError, match="Unexpected snapshot root"):
        training.inspect_candidate(pilot, 2)
