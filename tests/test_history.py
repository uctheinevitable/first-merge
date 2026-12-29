"""Sample data only. Historical archives and GitHub responses are local fixtures."""

from pathlib import Path
from unittest.mock import Mock
from zipfile import ZipFile

import duckdb
import pytest

from backend.ingest.github import GitHubClient, GitHubError
from backend.ingest.snapshot import Snapshot, fetch_snapshot
from ml.data import history
from ml.data.history import Case, summarize, verify
from ml.data.patches import parse_patch
from ml.data.split import Instance, Partition, manifest_bytes


SHA = "a" * 40
ROW = Instance("demo/repo", "demo__repo-1", SHA)
PATCH = """diff --git a/old.py b/new.py
rename from old.py
rename to new.py
--- a/old.py
+++ b/new.py
@@ -1,2 +1,2 @@
 keep
-old
+new
@@ -4,0 +5,2 @@
+extra
+another
"""


def test_rename_and_multiple_hunks() -> None:
    change, = parse_patch(PATCH)
    assert change.path == "old.py"
    assert change.removed == (2,)
    assert change.inserted_after == (2, 4)
    assert change.original == ((1, "keep"), (2, "old"))


def test_deletion_and_header_like_content() -> None:
    change, = parse_patch(
        "diff --git a/a.py b/a.py\n--- a/a.py\n+++ /dev/null\n"
        "@@ -1 +0,0 @@\n--- content\n\\ No newline at end of file\n"
    )
    assert change.original == ((1, "-- content"),)
    assert change.excluded is None


def test_file_and_issue_exclusions_are_separate() -> None:
    patch = (
        "diff --git a/n.py b/n.py\n--- /dev/null\n+++ b/n.py\n@@ -0,0 +1 @@\n+new\n"
        "diff --git a/a.md b/a.md\n--- a/a.md\n+++ b/a.md\n@@ -1 +1 @@\n-old\n+new\n"
    )
    cases = [Case(ROW, tuple(parse_patch(patch))), Case(ROW, (), "invalid")]
    assert summarize(cases) == {
        "validation_instances": 2, "with_python_targets": 0, "no_python_target": 1,
        "patch_errors": {"invalid": 1}, "excluded_files": {"new_file": 1, "non_python": 1},
    }


@pytest.mark.parametrize("patch", [
    "", PATCH.replace("a/old.py", "a/../old.py"), PATCH.replace("+another\n", ""),
    PATCH.replace("@@ -1,2", "@@ -0,2"),
])
def test_invalid_patch_is_not_partially_scored(patch: str) -> None:
    with pytest.raises(ValueError):
        parse_patch(patch)


def test_historical_cache_uses_exact_sha(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    api = Mock(side_effect=[({"id": 42, "visibility": "public"}, ""), ({"sha": SHA}, "")])
    monkeypatch.setattr(GitHubClient, "_get", api)
    archive = tmp_path / "42" / f"{SHA}.zip"
    archive.parent.mkdir()
    with ZipFile(archive, "w") as output:
        output.writestr(f"repo-{SHA}/old.py", b"keep\r\nold\r\nthree\r\nfour")
    snapshot = fetch_snapshot(ROW.repo, base_commit=SHA, root=tmp_path)
    api.assert_called_with(f"/repos/demo/repo/commits/{SHA}")
    assert snapshot.cached
    case = Case(ROW, tuple(parse_patch(PATCH)))
    assert verify(case, snapshot)[0]["old_lines_checked"] == 2
    wrong = Case(ROW, tuple(parse_patch(PATCH.replace("-old\n", "-wrong\n"))))
    with pytest.raises(ValueError, match="Old text mismatch"):
        verify(wrong, snapshot)
    with pytest.raises(ValueError, match="Wrong historical"):
        verify(case, Snapshot(42, "b" * 40, archive, True))


def test_no_fallback_to_head(monkeypatch: pytest.MonkeyPatch) -> None:
    api = Mock(side_effect=[({"id": 42, "visibility": "public"}, ""), ({"sha": "b" * 40}, "")])
    monkeypatch.setattr(GitHubClient, "_get", api)
    with pytest.raises(GitHubError, match="full commit SHA"):
        GitHubClient().snapshot_ref(ROW.repo, base_commit="HEAD")
    api.assert_not_called()
    with pytest.raises(GitHubError, match="different historical commit"):
        GitHubClient().snapshot_ref(ROW.repo, base_commit=SHA)


def test_frozen_order_and_patch_lookup(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """The manifest defines positions even when the Parquet join returns a different order."""
    other = Instance(ROW.repo, "demo__repo-2", "b" * 40)
    split = Partition(42, [], [ROW, other], [], 0)
    manifest = tmp_path / "split.json"
    manifest.write_bytes(manifest_bytes(split))
    source = tmp_path / "sample.parquet"
    with duckdb.connect(":memory:") as db:
        db.execute("""
            CREATE TABLE sample(repo VARCHAR, instance_id VARCHAR, base_commit VARCHAR, patch VARCHAR)
        """)
        db.executemany("INSERT INTO sample VALUES (?, ?, ?, ?)", [
            (other.repo, other.instance_id, other.base_commit, ""),
            (ROW.repo, ROW.instance_id, ROW.base_commit, PATCH),
        ])
        db.table("sample").write_parquet(str(source))
    monkeypatch.setattr(history, "MANIFEST", manifest)
    monkeypatch.setattr(history, "build_split", lambda: split)
    monkeypatch.setattr(history, "acquire", lambda dataset: (source, True))
    first, second = history.load_cases()
    assert first.instance == ROW and first.targets[0].path == "old.py"
    assert second.instance == other and second.error == "Missing Git patch"
    manifest.write_bytes(b"{}")
    with pytest.raises(ValueError, match="frozen split differs"):
        history.load_cases()
