"""Exercise FastAPI over ASGI without adding a test client dependency."""

import asyncio
from pathlib import Path
import re
from unittest.mock import MagicMock, Mock
from urllib.parse import urlsplit

import pytest
import psycopg

from backend.main import app
from backend.api import repositories
from backend.ingest import jobs
from backend.ingest.github import GitHubError
from backend.ingest.sync import SyncResult
from database.queries import board

STATIC = Path(__file__).resolve().parents[1] / "web/static"


def fetch(url: str, target: str = "", method: str = "GET", status: int = 200,
          body: bytes = b"") -> str:
    parts = urlsplit(url)
    messages: list[dict] = []

    async def send(message: dict) -> None:
        messages.append(message)

    async def receive() -> dict:
        return {"type": "http.request", "body": body}

    scope = {
        "type": "http", "http_version": "1.1", "scheme": "http",
        "method": method, "path": parts.path, "query_string": parts.query.encode(),
        "headers": [(b"host", b"localhost"), (b"hx-target", target.encode())],
    }
    if target:
        scope["headers"].append((b"hx-request", b"true"))
    asyncio.run(app(scope, receive, send))
    assert messages[0]["status"] == status
    return b"".join(m.get("body", b"") for m in messages).decode()


@pytest.fixture(autouse=True)
def board_rows(monkeypatch: pytest.MonkeyPatch) -> Mock:
    # Sample data. UI tests never open the development database.
    query = Mock(return_value=[
        board.BoardIssue("demo/one", 248, "Fix <script>", ["a&b"], False, 1, False),
        board.BoardIssue("demo/two", 248, "Second", [], False, 0, None),
        board.BoardIssue("demo/one", 243, "Third", [], True, 3, True),
    ])
    monkeypatch.setattr(board, "open_issues", query)
    return query


@pytest.fixture
def local_index(monkeypatch: pytest.MonkeyPatch) -> Mock:
    monkeypatch.setattr(repositories, "imports", jobs.Imports())
    monkeypatch.setattr(repositories, "summaries", lambda: [])
    monkeypatch.setattr(jobs, "connect", MagicMock())
    monkeypatch.setattr(jobs, "remove_local", Mock())
    sync = Mock(return_value=SyncResult(3, False))
    monkeypatch.setattr(jobs, "sync_issues", sync)
    return sync


@pytest.mark.parametrize("url", [
    "/", "/repositories", "/issues/248", "/issues/243", "/issues/237",
    "/issues/221", "/contributions", "/evaluation", "/styleguide",
])
def test_page(url: str, local_index: Mock) -> None:
    html = fetch(url)
    if url == "/":
        assert "Sample data" not in html and "All repositories" in html
    elif url == "/repositories":
        assert "Sample data" not in html and 'hx-post="/repositories"' in html
    else:
        assert "Sample data" in html
    for token in ("og:image", "twitter:card", "theme-color", "mark.svg", "app.css",
                  "htmx-2.0.4.min.js", 'id="theme"', "app.js"):
        assert token in html


def test_filters_and_escaping(board_rows: Mock) -> None:
    html = fetch("/?beginner=true&clear=true&free=true&recent=true", "results")
    board_rows.assert_called_once_with("", True, True, True, "active", "")
    assert "demo/one#248" in html and "demo/two" not in html and "#243" not in html
    assert "1 hidden" in html and "&lt;script&gt;" in html and "a&amp;b" in html
    assert "<html" not in html
    board_rows.return_value = []
    html = fetch("/?q=%3Cscript%3E")
    assert "No matching issues" in html and "&lt;script&gt;" in html


def test_repository_board_links(board_rows: Mock) -> None:
    html = fetch("/")
    for repo in ["demo/one", "demo/two"]:
        assert f'href="https://github.com/{repo}/issues/248"' in html
    assert 'href="/issues/248"' not in html and "PR status unverified" in html
    scoped = fetch("/?repo=demo%2Fone&sort=title")
    board_rows.assert_called_with("", False, False, False, "title", "demo/one")
    assert 'name="repo" value="demo/one"' in scoped


def test_board_empty_and_unavailable(board_rows: Mock) -> None:
    board_rows.return_value = []
    assert "Add or refresh a repository" in fetch("/")
    board_rows.side_effect = psycopg.OperationalError("private details")
    html = fetch("/", "results", status=503)
    assert "Check PostgreSQL" in html and "private details" not in html


def test_issue_fragments() -> None:
    assert "parse_row" in fetch("/issues/248", "brief-body")
    assert "test_csv.py" in fetch("/issues/248?question=test", "answer")
    assert "Low confidence" in fetch("/issues/237")


def test_preview() -> None:
    assert "Retry" in fetch("/preview/analyse?stage=1&fail=true", status=503)
    assert "View patch trail" in fetch("/preview/analyse?stage=3")
    fetch("/contributions/248/2", method="POST", status=303)


def test_local_assets() -> None:
    for font in ["plex", "mono"]:
        assert (STATIC / f"fonts/{font}.ttf").read_bytes()[:4] == b"\x00\x01\x00\x00"
    assert "2.0.4" in (STATIC / "vendor/htmx-2.0.4.min.js").read_text(encoding="utf-8")
    png = (STATIC / "preview.png").read_bytes()
    assert png[16:24] == (1200).to_bytes(4) + (630).to_bytes(4)


def test_board_controls() -> None:
    page = fetch("/")
    for asset in ("css/app.css", "mark.svg"):
        version = (STATIC / asset).stat().st_mtime_ns
        assert f"/static/{asset}?v={version}" in page
    assert '<article class="issue-row">' in page
    assert '<span class="busy">Searching…</span>' in page
    assert "Search issues" in page and "Sort by" in page
    assert ">Reset<" not in page and "Sorted by" not in page
    assert ">Reset<" not in fetch("/?sort=title", "results")
    assert ">Reset<" in fetch("/?q=csv", "results")
    assert ">Reset<" in fetch("/?free=true", "results")


def test_single_card_update() -> None:
    html = fetch("/contributions/248/2", "issue-248", "POST")
    assert "Stage 3 of 6" in html and html.count("✓") == 2
    assert html.count('aria-current="step"') == 1
    assert "issue-243" not in html and "<html" not in html


def test_index_fragments(local_index: Mock, monkeypatch: pytest.MonkeyPatch) -> None:
    assert "responseHandling" in fetch("/repositories")
    html = fetch("/repositories", "job", "POST",
                 body=b"url=https%3A%2F%2Fgithub.com%2Fdemo%2Fproject%2F")
    assert "Connecting to PostgreSQL" in html
    assert local_index.call_args.args[1] == "demo/project"
    monkeypatch.setattr(repositories, "summaries", lambda: [(42, "demo/project", 3)])
    poll = re.search(r'hx-get="(/repositories/jobs/[a-f0-9]+)"', html)
    assert poll
    done = fetch(poll[1], "job")
    assert "Imported from GitHub" in done and "3 open issues" in done
    assert "hx-swap-oob" in done and "hx-confirm" in done
    assert "/repositories/42/remove" in done and "hx-trigger" not in done


def test_repository_validation(local_index: Mock) -> None:
    for url in ("https://github.com.evil/demo/repo", "https://github.com/demo/repo/tree/main",
                "http://github.com/demo/repo", "https://github.com/demo/.."):
        html = fetch("/repositories", "job", "POST", 422, f"url={url}".encode())
        assert "Enter a public repository URL" in html
    local_index.assert_not_called()


def test_retry_and_cache_hit(local_index: Mock) -> None:
    local_index.side_effect = [GitHubError("Unavailable"), SyncResult(0, True)]
    for message in ("Retry", "Loaded from cache"):
        html = fetch("/repositories", "job", "POST", body=b"url=https://github.com/demo/repo")
        poll = re.search(r'hx-get="(/repositories/jobs/[a-f0-9]+)"', html)
        assert poll and message in fetch(poll[1], "job")
    assert "Retry" in fetch("/repositories/jobs/expired", "job")


def test_active_import_and_local_removal(local_index: Mock) -> None:
    fetch("/repositories/42/remove", method="POST", status=403)
    assert "No repositories" in fetch("/repositories/42/remove", "index-summary", "POST")
    jobs.remove_local.assert_called_once_with(42)
    job = repositories.imports.start("demo/repo")
    assert job and job.key in fetch("/repositories")
    fetch("/repositories", "job", "POST", 409, b"url=https://github.com/demo/repo")
    assert "Wait for the import" in fetch("/repositories/42/remove", "index-summary", "POST")
    jobs.remove_local.assert_called_once()
    local_index.assert_not_called()


def test_empty_evaluation() -> None:
    page = fetch("/evaluation")
    assert "Acc@5" in page and "Recall@5" in page and "MRR" in page
    assert page.count(">—</td>") == 16
    assert "Step 5" not in page and "not available yet" in page
