"""Exercise FastAPI over ASGI without adding a test client dependency."""

import asyncio
from contextlib import nullcontext
from functools import partial
import json
from pathlib import Path
import re
from unittest.mock import MagicMock, Mock
from uuid import UUID
from zipfile import ZipFile
from urllib.parse import urlsplit

import pytest
import psycopg

from backend.main import app
from backend.api import briefs, contributions, evaluation, repositories
from backend.brief import jobs as brief_jobs
from backend.brief import first as brief_builder
from backend.brief import gemini
from backend.brief import search as brief_search
from backend.index.fixed_chunks import VERSION as FIXED_VERSION
from backend.index.pipeline import index_snapshot
from backend.ingest.snapshot import Snapshot
from database.queries import indexing
from backend.ingest import jobs
from backend.ingest.github import GitHubClient, GitHubError, RateLimited
from backend.ingest.sync import SyncResult
from database.queries import board
from database.queries import repositories as repository_queries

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


@pytest.fixture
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
    "/issues/221", "/preview/contributions", "/evaluation", "/styleguide",
])
def test_page(url: str, local_index: Mock, board_rows: Mock, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(evaluation, "dashboard", Mock(return_value={}))
    html = fetch(url)
    if url == "/":
        assert "Sample data" not in html and "All repositories" in html
    elif url == "/repositories":
        assert "Sample data" not in html and 'hx-post="/repositories"' in html
    elif url == "/evaluation":
        assert "Sample data" not in html and "Validation subset" in html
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
        assert f'href="/brief/{repo}/248"' in html
    assert "Analyse issue" in html
    assert 'href="/issues/248"' not in html and "PR status unverified" in html
    scoped = fetch("/?repo=demo%2Fone&sort=title")
    board_rows.assert_called_with("", False, False, False, "title", "demo/one")
    assert 'name="repo" value="demo/one"' in scoped


@pytest.fixture
def brief_page(db: psycopg.Connection, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> str:
    # Sample data. Use the same rollback-only connection for the background task.
    monkeypatch.setattr(briefs, "analyses", brief_jobs.Analyses())
    for module in (briefs, brief_jobs, board, contributions):
        monkeypatch.setattr(module, "connect", lambda: nullcontext(db))
    monkeypatch.setattr(brief_jobs, "build_brief", partial(brief_jobs.build_brief, root=tmp_path))
    db.execute("INSERT INTO repositories (github_id, full_name) VALUES (42, 'demo/project')")
    db.execute("""
        INSERT INTO issues (github_id, repository_id, number, title, body, state,
                            labels, assignees, created_at, updated_at)
        VALUES (1, 42, 7, 'Fix parse <script>', '<em>parse</em>', 'open', '{}', '{}', now(), now())
    """)
    return "/brief/demo/project/7"


def poll_brief(page: str, status: int = 200) -> str:
    poll = re.search(r'hx-get="(/analysis/[a-f0-9]+)"', page)
    assert poll is not None
    return fetch(poll.group(1), "analysis", status=status)


def test_persistent_tracker(db: psycopg.Connection, brief_page: str) -> None:
    """Sample data. Refreshing a brief or tracker must not mutate manual progress."""
    indexing.begin_snapshot(db, 42, "demo/project", "b" * 40)
    empty = fetch("/contributions")
    assert "No contributions yet" in empty and "Sample data" not in empty
    assert 'hx-post="/contributions/track/1"' in poll_brief(fetch(brief_page))
    assert "No contributions yet" in fetch("/contributions")
    started = fetch("/contributions/track/1", "tracking", "POST")
    assert "Tracking · Exploring" in started and '/contributions#issue-1' in started
    page = fetch("/contributions")
    assert "demo/project · #7" in page and "Fix parse &lt;script&gt;" in page
    assert 'href="/brief/demo/project/7"' in page and "Stage history (1)" in page
    card = fetch("/contributions/1/stage/2", "issue-1", "POST")
    assert "Stage 3 of 6 · Reproducing" in card and "Stage history (2)" in card
    assert card.count('aria-current="step"') == 1 and "<html" not in card
    assert "Tracking · Reproducing" in poll_brief(fetch(brief_page))
    assert "Tracking · Reproducing" in fetch("/contributions/track/1", "tracking", "POST")
    assert "Stage history (2)" in fetch("/contributions")
    assert "Unknown stage" in fetch("/contributions/1/stage/6", "issue-1", "POST", 422)
    assert "Track this issue" in fetch("/contributions/2/stage/1", "issue-2", "POST", 404)
    assert "no longer open" in fetch("/contributions/track/2", "tracking", "POST", 404)
    fetch("/contributions/1/stage/5", method="POST", status=403)
    db.execute("UPDATE issues SET state = 'closed'")
    closed = fetch("/contributions")
    assert "Closed in the local issue cache" in closed and "Stage 3 of 6" in closed
    assert 'href="/brief/demo/project/7"' not in closed


def test_tracker_unavailable(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(contributions, "connect", Mock(side_effect=psycopg.Error("private detail")))
    page = fetch("/contributions", status=503)
    assert "Tracker unavailable" in page and "private detail" not in page
    assert "Could not track" in fetch("/contributions/track/1", "tracking", "POST", 503)
    assert "Could not save" in fetch("/contributions/1/stage/1", "issue-1", "POST", 503)


def test_live_brief(db: psycopg.Connection, brief_page: str) -> None:
    indexing.begin_snapshot(db, 42, "demo/project", "a" * 40)
    sid = indexing.begin_snapshot(db, 42, "demo/project", "b" * 40)
    file_id = indexing.save_file(db, sid, "src/main.py", "c" * 64, "v1")
    db.execute(indexing.INSERT_CODE, (file_id, UUID(int=1), "parse", 4, 5,
                                     "d" * 64, "def parse():\n    return '<script>'"))
    page = fetch(brief_page)
    assert "Fix parse &lt;script&gt;" in page and "Sample data" not in page
    assert "Reading the cached issue" in page and 'hx-target="#analysis"' in page
    trail = poll_brief(page)
    assert "Patch trail" in trail and "<html" not in trail
    assert "https://github.com/demo/project/blob/" + "b" * 40 + "/src/main.py#L4-L5" in trail
    assert "&lt;em&gt;parse&lt;/em&gt;" in trail and "&lt;script&gt;" in trail
    assert "No matching documentation" in trail and "Sample data" not in trail
    assert "No matching Python tests" in trail and "No test command identified" in trail
    assert "No checked history" in trail and "backend.ingest.history demo/project" in trail
    assert "May I work on #7?" in trail and "textarea readonly" in trail


def test_live_explanation_is_opt_in_and_cached(
    db: psycopg.Connection, brief_page: str, monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Sample data. Only the explicit POST may contact the mocked provider."""
    sid = indexing.begin_snapshot(db, 42, "demo/project", "a" * 40)
    file_id = indexing.save_file(db, sid, "src/main.py", "c" * 64, "v1")
    db.execute(indexing.INSERT_CODE, (file_id, UUID(int=1), "parse", 4, 4,
                                     "d" * 64, "def parse(): pass"))
    db.execute("UPDATE issues SET assignees = ARRAY['demo']")
    monkeypatch.setenv("GEMINI_API_KEY", "sample-key")
    monkeypatch.setenv("GEMINI_MODEL", gemini.MODEL)
    post = Mock()
    monkeypatch.setattr(gemini, "_post", post)
    trail = poll_brief(fetch(brief_page))
    assert "Someone is already working on this" in trail and "May I work" not in trail
    assert "Explain issue" in trail
    panel = re.search(r'hx-post="(/analysis/([a-f0-9]+)/explanation)"', trail)
    assert panel is not None
    url, key = panel.groups()
    job = briefs.analyses.get(key)
    assert job and job.result and job.result.code
    evidence = job.result.code[0].evidence_id
    assert "Explain issue" in fetch(url, "explanation")
    post.assert_not_called()
    claims = [{"text": "Inspect <script>parse</script>.", "references": [evidence]}]
    post.return_value = (200, "", {
        "modelVersion": gemini.MODEL,
        "usageMetadata": {"promptTokenCount": 100, "candidatesTokenCount": 10},
        "candidates": [{"finishReason": "STOP", "content": {"parts": [{"text": json.dumps(claims)}]}}],
    })
    pending = fetch(url, "explanation", "POST")
    assert f'hx-get="{url}"' in pending and 'aria-busy="true"' in pending
    answer = fetch(url, "explanation")
    assert "Inspect &lt;script&gt;parse&lt;/script&gt;" in answer
    assert "src/main.py#L4" in answer and "USD 0.000055" in answer
    assert "Patch trail" not in answer and "Draft comment" not in answer
    assert fetch(url, "explanation", "POST") == answer
    cached = poll_brief(fetch(brief_page))
    assert "No new call on this view" in cached and "Update explanation" not in cached
    db.execute("UPDATE briefs SET prompt_version = 'explanation-v1'")
    prior = poll_brief(fetch(brief_page))
    assert "Earlier prompt" in prior and "Update explanation" in prior
    post.assert_called_once()


def test_issue_question_panel(
    db: psycopg.Connection, brief_page: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Sample data. Both retrieval and accounting are real, Gemini is mocked."""
    sid = indexing.begin_snapshot(db, 42, "demo/project", "a" * 40)
    file_id = indexing.save_file(db, sid, "src/main.py", "c" * 64, "v1")
    db.execute(indexing.INSERT_CODE, (file_id, UUID(int=1), "parse", 4, 4,
                                     "d" * 64, "def parse(): pass"))
    monkeypatch.setattr(brief_jobs, "answer", partial(brief_jobs.answer, root=tmp_path))
    monkeypatch.setenv("GEMINI_API_KEY", "sample-key")
    monkeypatch.setenv("GEMINI_MODEL", gemini.MODEL)
    post = Mock()
    monkeypatch.setattr(gemini, "_post", post)
    trail = poll_brief(fetch(brief_page))
    assert "Ask about this issue" in trail
    panel = re.search(r'hx-post="(/analysis/([a-f0-9]+)/question)"', trail)
    assert panel is not None
    url, key = panel.groups()
    job = briefs.analyses.get(key)
    assert job and job.result
    assert "Enter a question" in fetch(url, "question-panel", "POST", 422, b"question=+++")
    assert "Enter a question" in fetch(url, "question-panel", "POST", 422, b"question=" + b"x" * 161)
    post.assert_not_called()
    claim = {"text": "Check <em>parse</em>.", "references": [job.result.code[0].evidence_id]}
    post.return_value = (200, "", {
        "modelVersion": gemini.MODEL,
        "usageMetadata": {"promptTokenCount": 100, "candidatesTokenCount": 10},
        "candidates": [{"finishReason": "STOP", "content": {"parts": [{"text": json.dumps([claim])}]}}],
    })
    body = b"question=Where+is+parse+%3Cprivateword%3E%3F"
    pending = fetch(url, "question-panel", "POST", body=body)
    assert f'hx-get="{url}"' in pending and "&lt;privateword&gt;" in pending
    result = fetch(url, "question-panel")
    assert "Check &lt;em&gt;parse&lt;/em&gt;" in result and "src/main.py#L4" in result
    assert "Question totals" in result and "Draft comment" not in result
    assert fetch(url, "question-panel", "POST", body=body) == result
    post.assert_called_once()
    assert b"privateword" not in post.call_args.args[1]
    assert db.execute("SELECT purpose, outcome FROM llm_calls").fetchall() == [("question", "success")]
    assert db.execute("SELECT owner_token, explanation FROM briefs").fetchone() == (None, None)
    assert "expired" in fetch("/analysis/expired/question", "question-panel", status=410)


def test_unavailable_explanation_keeps_local_trail(
    db: psycopg.Connection, brief_page: str, monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Sample data. A failed generation still shows the real attempt and unknown usage."""
    sid = indexing.begin_snapshot(db, 42, "demo/project", "a" * 40)
    file_id = indexing.save_file(db, sid, "main.py", "c" * 64, "v1")
    db.execute(indexing.INSERT_CODE, (file_id, UUID(int=1), "parse", 1, 1,
                                     "d" * 64, "def parse(): pass"))
    monkeypatch.setenv("GEMINI_API_KEY", "sample-key")
    monkeypatch.setenv("GEMINI_MODEL", gemini.MODEL)
    monkeypatch.setattr(gemini, "_post", Mock(return_value=(429, "", {"error": {"message": "Daily quota"}})))
    page = fetch(brief_page)
    trail = poll_brief(page)
    panel = re.search(r'hx-post="(/analysis/[a-f0-9]+/explanation)"', trail)
    assert panel is not None
    fetch(panel[1], "explanation", "POST")
    failed = poll_brief(page)
    assert "Daily Gemini quota" in failed and "Retry explanation" in failed
    assert "Unknown" in failed and "main.py#L1" in failed and "Draft comment" in failed
    assert "expired" in fetch("/analysis/expired/explanation", "explanation", status=410)


def test_similar_issue_links_and_escaped_titles(db: psycopg.Connection, brief_page: str) -> None:
    """Sample data. The real route must distinguish discussions from verified fixes."""
    indexing.begin_snapshot(db, 42, "demo/project", "b" * 40)
    db.execute("""
        INSERT INTO issues (github_id, repository_id, number, title, state, labels, assignees,
                            created_at, updated_at, closed_at, history_checked_at, closing_commit_sha)
        VALUES (101, 42, 8, 'Parse <script>', 'closed', '{}', '{}', now(), now(), now(), now(), %s),
               (102, 42, 9, 'Parse arguments', 'closed', '{}', '{}', now(), now(), now(), now(), NULL)
    """, ("a" * 40,))
    db.execute("""
        INSERT INTO pull_requests (github_id, repository_id, number, state, updated_at,
                                   title, merged_at, merge_commit_sha)
        VALUES (201, 42, 10, 'closed', now(), 'Fix <em>parse</em>', now(), %s)
    """, ("a" * 40,))
    db.execute("INSERT INTO issue_pr_links VALUES (101, 201, true)")
    trail = poll_brief(fetch(brief_page))
    assert "Similar closed issues" in trail and "Parse &lt;script&gt;" in trail
    assert "/demo/project/issues/8" in trail and "/demo/project/issues/9" in trail
    assert "/demo/project/pull/10" in trail and "Fix &lt;em&gt;parse&lt;/em&gt;" in trail
    assert trail.count("No verified merged PR") == 1


def test_live_contribution_rules(
    db: psycopg.Connection, brief_page: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Sample data. Rules should be visible even when no search results exist."""
    sha = "b" * 40
    indexing.begin_snapshot(db, 42, "demo/project", sha)
    archive = tmp_path / "guides.zip"
    with ZipFile(archive, "w") as output:
        output.writestr(f"project-{sha}/CONTRIBUTING.md", "Disclose AI use. <script>alert()</script>")
        output.writestr(f"project-{sha}/.github/PULL_REQUEST_TEMPLATE.md", "# PR\n- [ ] Add tests")
    snapshot = Snapshot(42, sha, archive, True)
    monkeypatch.setattr(brief_builder, "cached_source", Mock(return_value=("demo/project", snapshot)))
    trail = poll_brief(fetch(brief_page))
    assert trail.index("Disclose AI use") < trail.index("Patch trail")
    assert "&lt;script&gt;alert()&lt;/script&gt;" in trail and "<script>" not in trail
    assert "PR checklist" in trail and "Add tests" in trail
    assert f"/blob/{sha}/.github/PULL_REQUEST_TEMPLATE.md?plain=1#L2" in trail


def test_reproduction_trail(db: psycopg.Connection, brief_page: str) -> None:
    """Sample data. Ranked tests and documentation may also supply the checklist."""
    sid = indexing.begin_snapshot(db, 42, "demo/project", "b" * 40)
    test_id = indexing.save_file(db, sid, "tests/test_parse.py", "a" * 64, "v1")
    db.execute(indexing.INSERT_CODE, (test_id, UUID(int=1), "test_parse", 8, 8,
                                     "d" * 64, "def test_parse(): assert '<script>'"))
    guide = indexing.save_file(db, sid, "README.md", "c" * 64, "docs")
    db.execute(indexing.INSERT_DOCS, (guide, UUID(int=2), "Parse", 3, 4,
                                     "e" * 64, "# Parse\npytest -q"))
    trail = poll_brief(fetch(brief_page))
    assert "How to reproduce" in trail and "Suggested tests (1)" in trail
    assert "tests/test_parse.py#L8" in trail and "&lt;script&gt;" in trail
    assert "README.md?plain=1#L4" in trail and "pytest -q" in trail
    assert "FirstMerge has not run these tests" in trail


@pytest.mark.parametrize("shared", [True, False])
def test_hybrid_patch_trail(
    db: psycopg.Connection, brief_page: str, monkeypatch: pytest.MonkeyPatch, shared: bool,
) -> None:
    """Sample data. A weak hybrid hit keeps its escaped preview and pinned link."""
    sid = indexing.begin_snapshot(db, 42, "demo/project", "a" * 40)
    file_id = indexing.save_file(db, sid, "src/main.py", "c" * 64, FIXED_VERSION)
    db.execute(indexing.INSERT_CODE, (file_id, UUID(int=1), "window-0-9", 4, 4,
                                     "d" * 64, "parse = '<script>'"))
    semantic = [UUID(int=1)] if shared else []
    monkeypatch.setattr(brief_search, "_semantic", Mock(return_value=(semantic, 7)))
    trail = poll_brief(fetch(brief_page))
    assert "Hybrid search" in trail and "Keyword rank 1" in trail
    if shared:
        assert "Keyword rank 1 · Semantic rank 1" in trail and "Low confidence" not in trail
    else:
        assert trail.count("Low confidence") == 1
        assert "These files may be relevant, but the evidence is too weak to name a reliable starting point." in trail
        assert trail.index("Code and tests") < trail.index("Low confidence") < trail.index("/src/main.py#L4")
        assert str(1 / 61) not in trail
    assert "omitted 7 tokens" in trail and "window-0-9" not in trail
    assert "<h3>main.py</h3>" in trail and "/src/main.py#L4" in trail
    assert "&lt;script&gt;" in trail


def test_board_to_pinned_citations(
    db: psycopg.Connection, brief_page: str, tmp_path: Path
) -> None:
    """Sample data. Follow the board link through real chunking, ranking and rendering."""
    # A second repository has the same issue number and a newer snapshot.
    for repo_id, name, sha in [(42, "project", "a" * 40), (43, "other", "b" * 40)]:
        archive = tmp_path / f"{sha}.zip"
        with ZipFile(archive, "w") as output:
            output.writestr(f"{name}-{sha}/src/{name}.py",
                            b"# Sample data\r\n\r\ndef parse():\r\n    return 42\r\n")
            output.writestr(f"{name}-{sha}/README.md", b"# Parse\nRead the input.\n")
        index_snapshot(db, f"demo/{name}", Snapshot(repo_id, sha, archive, True),
                       cache_root=tmp_path / "chunks")
    db.execute("""
        INSERT INTO issues (github_id, repository_id, number, title, state,
                            labels, assignees, created_at, updated_at)
        VALUES (2, 43, 7, 'Parse other input', 'open', '{}', '{}', now(), now())
    """)
    rows = fetch("/?repo=demo%2Fproject&q=%237", "results")
    links = re.findall(r'href="(/brief/[^"]+)"', rows)
    assert links == [brief_page]
    trail = poll_brief(fetch(links[0]))
    base = "https://github.com/demo/project/blob/" + "a" * 40
    assert re.findall(r'href="([^"]+/blob/[^"]+)"', trail) == [
        base + "/src/project.py#L3-L4",
        base + "/README.md?plain=1#L1-L2",
    ]
    assert "<b>3</b>  def parse():" in trail and "<b>2</b>  Read the input." in trail
    assert "demo/other" not in trail
    # Every analysis receives a new opaque key for the opt-in explanation form.
    dynamic = r"/analysis/[a-f0-9]+/(?:explanation|question)"
    assert re.sub(dynamic, "", poll_brief(fetch(links[0]))) == re.sub(dynamic, "", trail)


def test_reanalysis_updates_commit_and_lines(
    db: psycopg.Connection, brief_page: str, tmp_path: Path
) -> None:
    """Sample data. The function stays identical but moves in a later commit."""
    previous = ""
    for sha, prefix, anchor in [("c" * 40, b"", "#L1-L2"), ("d" * 40, b"\n\n", "#L3-L4")]:
        archive = tmp_path / f"{sha}.zip"
        with ZipFile(archive, "w") as output:
            output.writestr(f"project-{sha}/main.py", prefix + b"def parse():\n    pass\n")
        index_snapshot(db, "demo/project", Snapshot(42, sha, archive, True),
                       cache_root=tmp_path / "chunks")
        trail = poll_brief(fetch(brief_page))
        if previous:
            assert previous not in trail
        previous = f"https://github.com/demo/project/blob/{sha}/main.py{anchor}"
        assert previous in trail


def test_unindexed_issue(brief_page: str) -> None:
    page = fetch(brief_page)
    assert "python -m backend.index.pipeline demo/project" in page
    assert "Retry analysis" in page and "/analysis/" not in page


def test_missing_issue(brief_page: str) -> None:
    assert "open issue cache" in fetch(brief_page + "0", status=404)


def test_expired_analysis(brief_page: str) -> None:
    assert "Retry analysis" in fetch("/analysis/expired", "analysis", status=410)


def test_analysis_failure_and_retry(
    db: psycopg.Connection, brief_page: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    indexing.begin_snapshot(db, 42, "demo/project", "a" * 40)
    with monkeypatch.context() as patch:
        patch.setattr(brief_jobs, "build_brief", Mock(side_effect=ValueError("private error")))
        error = poll_brief(fetch(brief_page), 503)
        assert "Retry analysis" in error and "private error" not in error
    assert "No matching code" in poll_brief(fetch(brief_page))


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
    fetch("/preview/contributions/248/2", method="POST", status=303)


def test_local_assets() -> None:
    for font in ["plex", "mono"]:
        assert (STATIC / f"fonts/{font}.ttf").read_bytes()[:4] == b"\x00\x01\x00\x00"
    assert "2.0.4" in (STATIC / "vendor/htmx-2.0.4.min.js").read_text(encoding="utf-8")
    png = (STATIC / "preview.png").read_bytes()
    assert png[16:24] == (1200).to_bytes(4) + (630).to_bytes(4)


def test_board_controls(board_rows: Mock) -> None:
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


@pytest.fixture
def github_requests(db: psycopg.Connection, monkeypatch: pytest.MonkeyPatch) -> Mock:
    # Route the background worker, summary and board through the same test transaction.
    for module in (jobs, repository_queries, board):
        monkeypatch.setattr(module, "connect", lambda: nullcontext(db))
    monkeypatch.setattr(repositories, "imports", jobs.Imports())
    monkeypatch.delenv("GITHUB_TOKEN", raising=False)
    get = Mock()
    monkeypatch.setattr(GitHubClient, "_get", get)
    return get


def import_project() -> str:
    html = fetch("/repositories", "job", "POST", body=b"url=https://github.com/demo/project")
    poll = re.search(r'hx-get="(/repositories/jobs/[a-f0-9]+)"', html)
    assert poll
    return fetch(poll[1], "job")


def sample_download(db: psycopg.Connection, title: str = "Sample data") -> list[tuple[object, str]]:
    # Sample data. Use the database clock so the seven-day filter stays deterministic.
    updated = db.execute("SELECT now()").fetchone()[0].isoformat()
    issue = {
        "id": 101, "number": 7, "title": title, "state": "open", "body": None,
        "labels": [{"name": "good first issue"}], "assignees": [],
        "created_at": updated, "updated_at": updated,
    }
    return [
        ({"id": 42, "full_name": "demo/project", "visibility": "public"}, ""),
        ([{"pull_request": {}}], '<next>; rel="next"'),
        ([issue], ""),
        ({"items": [issue], "incomplete_results": False}, ""),
    ]


def test_workflow_cache_hit(db: psycopg.Connection, github_requests: Mock) -> None:
    github_requests.side_effect = sample_download(db)
    assert "Imported from GitHub" in import_project()
    assert github_requests.call_count == 4
    before = db.execute("SELECT issues_synced_at FROM repositories").fetchone()
    assert "Loaded from cache" in import_project()
    assert "demo/project#7" in fetch("/")
    html = fetch("/?repo=demo%2Fproject&q=%237&free=true&beginner=true&clear=true&recent=true", "results")
    assert "1 open issue" in html and "https://github.com/demo/project/issues/7" in html
    assert github_requests.call_count == 4
    assert db.execute("SELECT issues_synced_at FROM repositories").fetchone() == before


def test_workflow_expired_refresh(db: psycopg.Connection, github_requests: Mock) -> None:
    github_requests.side_effect = sample_download(db)
    assert "Imported from GitHub" in import_project()
    db.execute("UPDATE repositories SET issues_synced_at = now() - interval '15 minutes'")
    github_requests.side_effect = sample_download(db, "Revised title")
    assert "Imported from GitHub" in import_project()
    assert "Revised title" in fetch("/")
    assert db.execute("SELECT count(*) FROM issues").fetchone() == (1,)
    assert "Loaded from cache" in import_project()
    assert github_requests.call_count == 8


def test_workflow_interrupted_refresh(db: psycopg.Connection, github_requests: Mock) -> None:
    github_requests.side_effect = sample_download(db)
    assert "Imported from GitHub" in import_project()
    stale = db.execute("""
        UPDATE repositories SET issues_synced_at = now() - interval '16 minutes'
        RETURNING issues_synced_at
    """).fetchone()
    download = sample_download(db, "Partial update")
    github_requests.side_effect = [download[0], (download[2][0], '<next>; rel="next"'), RateLimited(600)]
    error = import_project()
    assert "Retry" in error and "600 seconds" in error
    html = fetch("/")
    assert "Sample data" in html and "Partial update" not in html
    assert db.execute("SELECT issues_synced_at FROM repositories").fetchone() == stale
    github_requests.side_effect = sample_download(db, "Recovered")
    assert "Imported from GitHub" in import_project()
    assert "Recovered" in fetch("/")


def test_single_card_update() -> None:
    html = fetch("/preview/contributions/248/2", "issue-248", "POST")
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


@pytest.fixture
def evaluation_db(
    db: psycopg.Connection, monkeypatch: pytest.MonkeyPatch, tmp_path: Path,
) -> psycopg.Connection:
    """Keep local audit files and development runs outside the route tests."""
    monkeypatch.setattr(evaluation, "connect", lambda: nullcontext(db))
    monkeypatch.setattr(evaluation, "CACHE", tmp_path)
    monkeypatch.setattr(evaluation, "REPORTS", tmp_path)
    return db


def evaluation_run(db: psycopg.Connection, split: str = "validation", count: int = 2) -> int:
    """Sample data. Supply a clue group for each scored instance."""
    from database.queries.evaluation import start_run

    return start_run(
        db, method="bm25", dataset=evaluation.DATASETS[0].name,
        dataset_revision=evaluation.DATASETS[0].revision, split_name=split,
        manifest_sha256="b" * 64, seed=42, expected_count=count,
        settings={"clues": {"demo__one-1": ["file_path"]}}, hardware={"device": "cpu"},
    )


def test_empty_evaluation(evaluation_db: psycopg.Connection) -> None:
    from database.queries.evaluation import finish_run, save_result
    from ml.data.split import Instance

    db = evaluation_db
    pilot = evaluation_run(db, "validation-pilot", 1)
    save_result(db, pilot, Instance("demo/one", "pilot", "a" * 40), targets=())
    finish_run(db, pilot)
    evaluation_run(db)
    page = fetch("/evaluation")
    assert "No completed BM25 validation run" in page
    assert "python -m ml.eval.baseline --status" in page
    assert "Sample data" not in page and "0.00%" not in page


def test_costs_without_validation_run(evaluation_db: psycopg.Connection) -> None:
    """Sample data. Real usage is independent of the offline evaluation dataset."""
    from database.queries import accounting

    db = evaluation_db
    assert "No completed explanations yet" in fetch("/evaluation")
    sid = indexing.begin_snapshot(db, 42, "demo/project", "a" * 40)
    db.execute("""
        INSERT INTO issues (github_id, repository_id, number, title, state, labels, assignees,
                            created_at, updated_at)
        VALUES (1, 42, 7, 'Sample data', 'open', '{}', '{}', now(), now())
    """)
    row = db.execute("""
        INSERT INTO briefs (snapshot_id, issue_id, content_hash, model, prompt_version,
                            explanation, completed_at)
        VALUES (%s, 1, %s, %s, 'v1', '[{"text":"Sample data","references":["sample"]}]', now())
        RETURNING id
    """, (sid, "b" * 64, gemini.MODEL)).fetchone()
    assert row
    call = accounting.begin(db, gemini.MODEL, brief_id=row[0])
    accounting.finish(db, call, "success", 250, input_tokens=1000, output_tokens=100)
    page = fetch("/evaluation")
    assert "No completed BM25 validation run" in page
    assert "USD 0.00055" in page and "250.00 ms" in page
    assert "1 of 1 priced" in page and "estimate at list price" in page


def test_evaluation_results(evaluation_db: psycopg.Connection) -> None:
    from database.queries.evaluation import Prediction, finish_run, save_result
    from ml.data.split import Instance

    db = evaluation_db
    run = evaluation_run(db)
    ranking = tuple(Prediction(UUID(int=i), path, 1, 2, 1.0) for i, path in enumerate(
        ("other.py", "other.py", "src/<target>.py", "third.py", "fourth.py", "fifth.py", "sixth.py"), 1
    ))
    save_result(db, run, Instance("demo/one", "demo__one-1", "a" * 40),
                targets=("src/<target>.py", "missing.py"), candidates=ranking,
                final=ranking, latency_ms=12.25)
    save_result(db, run, Instance("demo/one", "excluded-2", "b" * 40), targets=())
    finish_run(db, run)
    evaluation_run(db)
    page = fetch("/evaluation")
    assert f"Run {run} · Seed 42" in page and "1 of 2 issues scored" in page
    assert "0.00%" in page and "50.00%" in page and "0.5000" in page and "12.25 ms" in page
    assert "File path" in page and "demo/one" in page and "No matching local audit" in page
    assert "src/&lt;target&gt;.py" in page and "<target>" not in page
    assert page.count("other.py") == 1 and "fifth.py" in page and "sixth.py" not in page
    assert "Sample data" not in page and "No eligible target" in page
    excluded = fetch("/evaluation?outcome=no_target")
    assert "excluded-2" in excluded and "demo__one-1" not in excluded
    assert "No issues match this filter" in fetch("/evaluation?outcome=miss")


def test_evaluation_audit_and_paging(evaluation_db: psycopg.Connection, tmp_path: Path) -> None:
    import json
    from dataclasses import asdict
    from database.queries.evaluation import finish_run, save_result
    from ml.data.split import Instance

    db = evaluation_db
    run = evaluation_run(db, count=11)
    for i in range(11):
        save_result(db, run, Instance("demo/one", f"demo-{i:02}", "c" * 40), targets=())
    finish_run(db, run)
    payload = {
        "sources": [asdict(item) for item in evaluation.DATASETS],
        "summary": {"train_instances": 1234, "test_instances": 50, "shared_repositories": 2,
                    "possible_shared_instances": 4, "eligible_without_shared_repositories": 850},
    }
    audit = tmp_path / "audit.json"
    audit.write_text(json.dumps(payload), encoding="utf-8")
    page = fetch("/evaluation?outcome=no_target&page=2")
    assert "1,234 SWE-bench" in page and "850 candidates" in page
    assert "No issues could be scored" in page and "0.00%" not in page
    assert "Page 2 of 2" in page and "demo-10" in page and "demo-09" not in page
    assert "outcome=no_target&amp;page=1#issues" in page
    payload["sources"][0]["revision"] = "old"
    audit.write_text(json.dumps(payload), encoding="utf-8")
    assert "No matching local audit" in fetch("/evaluation")


def test_evaluation_comparisons(evaluation_db: psycopg.Connection, tmp_path: Path) -> None:
    """Sample data. The baseline filter must leave the paired experiment tables intact."""
    import json
    from database.queries.evaluation import Prediction, finish_run, save_result
    from ml.data.split import Instance

    run = evaluation_run(evaluation_db, count=1)
    matches = (Prediction(UUID(int=1), "demo.py", 1, 2, 1.0),)
    save_result(evaluation_db, run, Instance("demo/one", "demo__one-1", "a" * 40),
                targets=("demo.py",), candidates=matches, final=matches, latency_ms=4.0)
    finish_run(evaluation_db, run)
    common = dict(scope="Frozen validation subset", manifest_sha256="b" * 64, expected=1,
                  paired=1, paired_ids=["demo__one-1"], bootstrap_draws=2000)
    scores = dict(acc_at_5=1, recall_at_5=1, mrr=1, candidate_recall_at_50=1,
                  p50_ms=4, p95_ms=5, index_seconds=90, peak_mib=512)
    bounds = {"acc_at_5": [-0.02, 0.12]}
    runs = {"bm25": 6, "dense": 7, "hybrid": 4}
    retrieval = dict(
        common, runs=runs, model="jinaai/jina-code-embeddings-0.5b",
        coverage={k: dict(saved=1, scored=1, unpaired=0) for k in runs},
        metrics={k: scores for k in runs},
        intervals_95={k: bounds for k in ("dense_minus_bm25", "hybrid_minus_bm25",
                                         "hybrid_minus_dense")},
    )
    path = tmp_path / "retrieval-sample.json"
    path.write_text(json.dumps(retrieval), encoding="utf-8")
    for kind, left, right, a, b in (("chunking", "ast", "fixed", 3, 4),
                                    ("embeddings", "jina", "bge", 4, 5)):
        pair = {**common, "method": "hybrid", f"{right}_minus_{left}_95": bounds}
        for name, number in ((left, a), (right, b)):
            pair.update({name: scores, f"{name}_run": number, f"{name}_saved": 1,
                         f"{name}_only_scored": []})
        (tmp_path / f"{kind}-sample.json").write_text(json.dumps(pair), encoding="utf-8")

    page = fetch("/evaluation?outcome=miss")
    for text in ("Hybrid · Run 4", "Fixed 480/64 · Run 4", "BGE Small · Run 5",
                 "1.50 min", "512.00 MiB", "-2.00 to +12.00", "No issues match"):
        assert text in page
    assert "Some comparisons are unavailable" not in page
    pair["jina_run"] = 8
    (tmp_path / "embeddings-sample.json").write_text(json.dumps(pair), encoding="utf-8")
    page = fetch("/evaluation")
    assert "BGE Small" not in page and "Fixed 480/64" in page
    for change in ({"scope": "Partial paired subset only"}, {"manifest_sha256": "a" * 64},
                   {"paired_ids": ["unknown"]}, {"metrics": {}}):
        path.write_text(json.dumps(retrieval | change), encoding="utf-8")
        assert "Retrieval experiments" not in fetch("/evaluation")
    path.write_text("{", encoding="utf-8")
    assert "BM25 baseline" in fetch("/evaluation")


def test_evaluation_ranking_reports(evaluation_db: psycopg.Connection, tmp_path: Path) -> None:
    """Sample data. Never mix a replay, warning sweep and audit from different runs."""
    import json
    from database.queries.evaluation import Prediction, finish_run, save_result
    from ml.data.split import Instance

    db = evaluation_db
    run = evaluation_run(db, count=1)
    matches = (Prediction(UUID(int=1), "demo.py", 1, 2, 1.0),)
    save_result(db, run, Instance("demo/one", "demo__one-1", "a" * 40),
                targets=("demo.py",), candidates=matches, final=matches, latency_ms=4.0)
    finish_run(db, run)
    common = dict(run_id=8, manifest="b" * 64, excluded={})
    scores = dict(scored=1, acc_at_5=1, recall_at_5=1, mrr=1, candidate_recall_at_50=1,
                  p50_ms=4, p95_ms=5)
    pair = dict(common, paired=1, issues={"demo__one-1": {}}, before=scores, after=scores,
                transitions=dict(kept=1, lost=0, gained=0, missed_both=0),
                intervals_95={"acc_at_5": [0, 0]})
    audit = dict(pair, method="hybrid_reranked", issue_counts=dict(missing_target=0, target_below_five=0))
    confidence = dict(common, scored=1, stage="candidate", rrf_k=60, depth=50,
                      thresholds=[dict(cutoff=2 / 70, accepted=dict(count=1, first_hits=1),
                                       warned=dict(count=0, first_hits=0))])
    (tmp_path / "rerank-analysis-8.json").write_text(json.dumps(audit), encoding="utf-8")
    (tmp_path / "confidence-8.json").write_text(json.dumps(confidence), encoding="utf-8")
    assert "Ranking and confidence" not in fetch("/evaluation")
    path = tmp_path / "traceback-boost-8.json"
    path.write_text(json.dumps(pair), encoding="utf-8")
    (tmp_path / "rerank-analysis-9.json").write_text("{", encoding="utf-8")
    page = fetch("/evaluation?outcome=miss")
    for label in ("Ranking and confidence", "Hybrid + BGE", "Traceback boost", "First-file warnings",
                  'data-label="Accuracy">—', "No issues match this filter"):
        assert label in page
    for change in ({"run_id": 9}, {"manifest": "a" * 64}, {"issues": {"wrong": {}}},
                   {"after": scores | {"mrr": -1}}, {"transitions": {}}):
        path.write_text(json.dumps(pair | change), encoding="utf-8")
        page = fetch("/evaluation")
        assert "Ranking and confidence" not in page and "BM25 baseline" in page


def test_evaluation_pilot_replay(
    evaluation_db: psycopg.Connection, tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Sample data. Exercise the actual report format with a different BM25 filter."""
    from hashlib import sha256
    import json
    from backend.retrieve.reranker import ScoredPair
    from database.queries.evaluation import Prediction, finish_run, save_result
    from ml.data.split import Instance
    from ml.eval.chunking import Evidence
    from ml.eval.metrics import IssueScore
    from ml.eval.pilot_analysis import Replay, analyze
    from ml.train.validation_cache import Shortlist, ValidationIssue

    monkeypatch.setattr(evaluation, "CACHE", tmp_path / "datasets")
    key = "demo__one-1"
    row = Instance("demo/one", key, "a" * 40)
    paths = ("a.py", "b.py", "c.py", "d.py", "e.py", "target.py")
    candidates = tuple(Prediction(UUID(int=i), p, 1, 2, 1 / i) for i, p in enumerate(paths, 1))
    run = evaluation_run(evaluation_db, count=1)
    save_result(evaluation_db, run, row, targets=("target.py",), candidates=candidates,
                final=candidates, latency_ms=10.0)
    finish_run(evaluation_db, run)
    assert "Fine-tuning results unavailable" in fetch("/evaluation")

    training = tmp_path / "training"
    manifest = training / "validation-run-8-v1" / "manifest.json"
    manifest.parent.mkdir(parents=True)
    manifest.write_text(json.dumps(dict(run=8, split_sha256="b" * 64, entries=[[key, "c" * 64]])),
                        encoding="utf-8")
    identity = dict(mode="pilot", validation=sha256(manifest.read_bytes()).hexdigest(), bf16=True)
    best = dict(step=260, issues=1, mrr=1.0)
    progress = training / "runs" / "pilot" / "progress.json"
    progress.parent.mkdir(parents=True)
    progress.write_text(json.dumps(dict(identity=identity, best=best)), encoding="utf-8")
    issue = ValidationIssue(Shortlist(row, "Sample data", ("target.py",), 10.0, candidates), paths)
    evidence = Evidence(IssueScore(1, 0, 1, 6, 10.0), 1, None, 6, 0, 0)
    base = Replay(tuple(ScoredPair(i, -i, 0, 0) for i in range(1, 7)), 5.0)
    tuned = Replay((ScoredPair(6, 1, 0, 0), *base.pairs[:5]), 6.0)
    data = analyze((issue,), {key: evidence}, {key: base}, {key: tuned})
    data.update(run=8, paired=1, candidates=6, excluded={}, training=identity, best=best,
                replay={"bf16_autocast": True})
    path = tmp_path / "pilot-comparison.json"
    path.write_text(json.dumps(data), encoding="utf-8")
    page = fetch("/evaluation?outcome=complete")
    for text in ('id="pilot-results"', 'data-label="Tuned BGE">100.00%', "Update 260",
                 "1 gained full coverage", "16.00 ms", "No issues match this filter"):
        assert text in page

    for change in ({"issues": {}}, {"excluded": {key: "no_target"}}, {"run": 9},
                   {"training": identity | {"validation": "different"}},
                   {"best": best | {"step": 520}}, {"metrics": {}}):
        path.write_text(json.dumps(data | change), encoding="utf-8")
        page = fetch("/evaluation")
        assert 'id="pilot-results"' not in page and "BM25 baseline" in page


def test_evaluation_unavailable(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(evaluation, "dashboard", Mock(side_effect=psycopg.OperationalError("private")))
    page = fetch("/evaluation", status=503)
    assert "Check PostgreSQL" in page and "private" not in page
    fetch("/evaluation?outcome=unknown", status=404)
    fetch("/evaluation?page=0", status=404)
