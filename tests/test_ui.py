"""Exercise FastAPI over ASGI without adding a test client dependency."""

import asyncio
from pathlib import Path
from urllib.parse import urlsplit

import pytest

from backend.main import app

STATIC = Path(__file__).resolve().parents[1] / "web/static"


def fetch(url: str, target: str = "", method: str = "GET", status: int = 200) -> str:
    parts = urlsplit(url)
    messages: list[dict] = []

    async def send(message: dict) -> None:
        messages.append(message)

    async def receive() -> dict:
        return {"type": "http.request", "body": b""}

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


@pytest.mark.parametrize("url", [
    "/", "/repositories", "/issues/248", "/issues/243", "/issues/237",
    "/issues/221", "/contributions", "/evaluation", "/styleguide",
])
def test_page(url: str) -> None:
    html = fetch(url)
    assert "Sample data" in html
    for token in ("og:image", "twitter:card", "theme-color", "mark.svg", "app.css",
                  "htmx-2.0.4.min.js", 'id="theme"', "app.js"):
        assert token in html


def test_filters_and_escaping() -> None:
    html = fetch("/?beginner=true&clear=true&free=true&recent=true", "results")
    assert "#248" in html and all(f"#{i}" not in html for i in [237, 243, 221])
    assert "<html" not in html
    html = fetch("/?q=%3Cscript%3E")
    assert "No matching issues" in html and "&lt;script&gt;" in html


def test_issue_fragments() -> None:
    assert "parse_row" in fetch("/issues/248", "brief-body")
    assert "test_csv.py" in fetch("/issues/248?question=test", "answer")
    assert "Low confidence" in fetch("/issues/237")


def test_preview() -> None:
    assert "Enter https://github.com/brook/streamkit" in fetch("/preview/index?url=invalid", status=422)
    assert "Read snapshot" in fetch("/preview/index?url=https://github.com/brook/streamkit")
    assert "Retry" in fetch("/preview/analyse?stage=1&fail=true", status=503)
    assert "View patch trail" in fetch("/preview/analyse?stage=3")
    fetch("/contributions/248/2", method="POST", status=303)
    fetch("/repositories/remove", method="POST", status=303)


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


def test_index_fragments() -> None:
    assert "responseHandling" in fetch("/repositories")
    assert "No repositories" in fetch("/repositories/remove", "index-summary", "POST")
    assert "hx-swap-oob" in fetch("/preview/index?stage=3", "job")


def test_empty_evaluation() -> None:
    page = fetch("/evaluation")
    assert "Acc@5" in page and "Recall@5" in page and "MRR" in page
    assert page.count(">—</td>") == 16
    assert "Step 5" not in page and "not available yet" in page
