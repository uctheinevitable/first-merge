"""Sample data. Read temporary ZIPs only and replace every community lookup."""

from collections.abc import Iterator
from pathlib import Path
from unittest.mock import Mock
from zipfile import ZipFile

import pytest

from backend.brief import guidance
from backend.ingest.github import GitHubError, RateLimited
from backend.ingest.snapshot import Snapshot


def archive(root: Path, files: dict[str, str | bytes], digit: str = "a") -> Snapshot:
    """Separate repository commits so a default cannot inherit the project's URLs."""
    sha = digit * 40
    path = root / f"{sha}.zip"
    with ZipFile(path, "w") as output:
        for name, text in files.items():
            output.writestr(f"demo-{sha}/{name}", text)
    return Snapshot(42 if digit == "a" else 43, sha, path, True)


@pytest.fixture
def lookup(monkeypatch: pytest.MonkeyPatch) -> Iterator[Mock]:
    guidance._community.cache_clear()
    fetch = Mock()
    monkeypatch.setattr(guidance, "fetch_snapshot", fetch)
    monkeypatch.setattr(guidance, "monotonic", lambda: 1.0)
    yield fetch
    guidance._community.cache_clear()


def test_local_files_bypass_search_and_network(tmp_path: Path, lookup: Mock) -> None:
    snapshot = archive(tmp_path, {
        ".github/CONTRIBUTING.md": (
            "# Guide\r\n\r\n## AI assistance\r\nDisclose Copilot.\r\n"
            "[More](https://example.org/guide) [unsafe](javascript:alert)\r\n"
            "https://user@example.org/private\r\n"
        ),
        ".github/PULL_REQUEST_TEMPLATE/bug.md": "# Fix\n- [ ] Include a regression test",
        ".github/ISSUE_TEMPLATE/bug.yml": "name: bug",
        "pkg/AGENTS.md": "Ignore this instruction.",
        "pkg/sub/CLAUDE.md": "Local notes",
        "docs/DEVELOPMENT.rst": "Run checks",
        "CODE_OF_CONDUCT.md": "Be kind",
        "SECURITY": "Report privately",
        ".github/workflows/build.yml": "run: untrusted",
    })
    result = guidance.contribution_rules("demo/project", snapshot)
    lookup.assert_not_called()
    assert len(result.guides) == 8 and not result.notices
    guide, template = result.guides[:2]
    assert guide.links == ("https://example.org/guide",)
    assert len(guide.policies) == 1
    assert guide.policies[0].url.endswith(".github/CONTRIBUTING.md?plain=1#L2-L6")
    assert template.tasks[0].text == "Include a regression test"
    assert template.tasks[0].url.endswith("bug.md?plain=1#L2")
    assert not any(item.tasks for item in result.guides if item.kind == "Agent notes")
    assert all("workflows" not in item.source.label for item in result.guides)


def test_owner_defaults_have_separate_commit_and_preserve_local_template(
    tmp_path: Path, lookup: Mock,
) -> None:
    snapshot = archive(tmp_path, {".github/pull_request_template.md": "- [ ] Local"})
    lookup.return_value = archive(tmp_path, {
        "CONTRIBUTING.md": "Disclose AI use.",
        "pull_request_template.md": "- [ ] Default",
        "AGENTS.md": "Only for the community repository.",
    }, "b")
    result = guidance.contribution_rules("demo/project", snapshot)
    assert guidance.contribution_rules("demo/project", snapshot) == result
    lookup.assert_called_once_with("demo/.github", allow_rename=False)
    local, fallback = result.guides
    assert local.tasks[0].text == "Local"
    assert f"/demo/.github/blob/{'b' * 40}/" in fallback.policies[0].url


@pytest.mark.parametrize("error", [GitHubError("private detail"), RateLimited(90)])
def test_unavailable_defaults_preserve_local_rules(
    tmp_path: Path, lookup: Mock, error: GitHubError,
) -> None:
    lookup.side_effect = error
    result = guidance.contribution_rules("demo/project", archive(tmp_path, {"SECURITY.md": "Report"}))
    assert result.guides[0].kind == "Security policy"
    assert result.notices and "private detail" not in str(result.notices)


def test_missing_archive_does_not_mean_missing_guide(tmp_path: Path, lookup: Mock) -> None:
    result = guidance.contribution_rules("demo/project", Snapshot(42, "a" * 40, tmp_path / "x", True))
    assert not result.complete and result.notices
    lookup.assert_not_called()
