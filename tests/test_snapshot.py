"""Sample data only. Both GitHub hosts are mocked."""

from io import BytesIO
from pathlib import Path
import stat
from unittest.mock import Mock
from zipfile import ZipFile, ZipInfo

import pytest

from backend.ingest import snapshot
from backend.ingest.github import GitHubClient, GitHubError


SHA = "a" * 40
PREFIX = f"demo-{SHA}/"


def archive(name: str = "src/demo.py") -> bytes:
    buffer = BytesIO()
    with ZipFile(buffer, "w") as output:
        output.writestr(PREFIX + name, b"# Sample data\r\n")
        output.writestr(PREFIX + "README.rst", b"Sample data")
        output.writestr(PREFIX + "docs/start.md", b"Sample data")
        output.writestr(PREFIX + "other.md", b"Sample data")
        link = ZipInfo(PREFIX + "link.py")
        link.external_attr = (stat.S_IFLNK | 0o777) << 16
        output.writestr(link, "src/demo.py")
    return buffer.getvalue()


@pytest.fixture
def hosts(monkeypatch: pytest.MonkeyPatch) -> tuple[Mock, Mock]:
    api = Mock(side_effect=[
        ({"id": 42, "visibility": "public"}, ""), ({"sha": SHA}, ""),
    ] * 2)
    monkeypatch.setattr(GitHubClient, "_get", api)
    host = Mock()
    monkeypatch.setattr(snapshot, "HTTPSConnection", host)
    return api, host


def test_moved_archive_uses_current_owner_and_original_commit(
    tmp_path: Path, hosts: tuple[Mock, Mock],
) -> None:
    api, host = hosts
    api.side_effect = [
        ({"id": 42, "visibility": "public", "full_name": "current/demo"}, ""),
        ({"sha": SHA}, ""),
    ]
    response = Mock(status=200)
    response.read.side_effect = [archive(), b""]
    host.return_value.getresponse.return_value = response
    result = snapshot.fetch_snapshot("old/demo", root=tmp_path, base_commit=SHA)
    assert result.archive == tmp_path / "42" / f"{SHA}.zip"
    host.return_value.request.assert_called_once_with(
        "GET", f"/current/demo/zip/{SHA}", headers={"User-Agent": "FirstMerge"}
    )


def test_community_lookup_rejects_a_different_owner(
    tmp_path: Path, hosts: tuple[Mock, Mock],
) -> None:
    api, host = hosts
    api.side_effect = [
        ({"id": 42, "visibility": "public", "full_name": "other/.github"}, ""),
        ({"sha": SHA}, ""),
    ]
    with pytest.raises(GitHubError, match="moved"):
        snapshot.fetch_snapshot("demo/.github", root=tmp_path, allow_rename=False)
    host.assert_not_called()


def test_pinned_snapshot_and_cache(
    tmp_path: Path, hosts: tuple[Mock, Mock], monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("GITHUB_TOKEN", "sample-token")
    api, host = hosts
    response = Mock(status=200)
    response.read.side_effect = [archive(), b""]
    host.return_value.getresponse.return_value = response
    first = snapshot.fetch_snapshot("demo/demo", root=tmp_path)
    assert not first.cached
    assert first.archive == tmp_path / "42" / f"{SHA}.zip"
    assert dict(first.files()) == {
        "src/demo.py": b"# Sample data\r\n",
        "README.rst": b"Sample data",
        "docs/start.md": b"Sample data",
    }
    assert snapshot.fetch_snapshot("demo/demo", root=tmp_path).cached
    assert api.call_count == 4
    api.assert_called_with("/repos/demo/demo/commits/HEAD")
    host.assert_called_once_with("codeload.github.com", timeout=30)
    host.return_value.request.assert_called_once_with(
        "GET", f"/demo/demo/zip/{SHA}", headers={"User-Agent": "FirstMerge"}
    )


@pytest.mark.parametrize("metadata, commit", [
    ({"id": 42, "visibility": "private"}, SHA),
    ({"id": 42, "visibility": "public"}, "short"),
])
def test_invalid_ref_stops_before_download(
    tmp_path: Path, hosts: tuple[Mock, Mock], metadata: dict[str, object], commit: str
) -> None:
    api, host = hosts
    api.side_effect = [(metadata, ""), ({"sha": commit}, "")]
    with pytest.raises(GitHubError):
        snapshot.fetch_snapshot("demo/demo", root=tmp_path)
    host.assert_not_called()


@pytest.mark.parametrize("failure", ["unsafe", "corrupt", "large", "interrupted"])
def test_no_partial_cache(
    tmp_path: Path, hosts: tuple[Mock, Mock], monkeypatch: pytest.MonkeyPatch, failure: str
) -> None:
    _, host = hosts
    response = Mock(status=200)
    host.return_value.getresponse.return_value = response
    if failure == "large":
        monkeypatch.setattr(snapshot, "MAX_DOWNLOAD", 10)
    response.read.side_effect = {
        "unsafe": [archive("../escape.py"), b""],
        "corrupt": [b"invalid", b""],
        "large": [archive(), b""],
        "interrupted": [b"partial", TimeoutError()],
    }[failure]
    with pytest.raises(GitHubError):
        snapshot.fetch_snapshot("demo/demo", root=tmp_path)
    assert not list((tmp_path / "42").iterdir())


def test_download_backoff(
    tmp_path: Path, hosts: tuple[Mock, Mock], monkeypatch: pytest.MonkeyPatch
) -> None:
    _, host = hosts
    sleep = Mock()
    monkeypatch.setattr(snapshot.time, "sleep", sleep)
    limited = Mock(status=429)
    limited.getheaders.return_value = [("Retry-After", "3")]
    limited.read.return_value = b""
    success = Mock(status=200)
    success.read.side_effect = [archive(), b""]
    host.return_value.getresponse.side_effect = [limited, success]
    assert snapshot.fetch_snapshot("demo/demo", root=tmp_path).archive.is_file()
    sleep.assert_called_once_with(3)
