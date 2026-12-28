"""Render full pages and small HTMX responses for the sample shell."""

from pathlib import Path
from typing import Literal

from fastapi import APIRouter, HTTPException, Request
from fastapi.responses import HTMLResponse, RedirectResponse
from starlette.responses import Response
from fastapi.templating import Jinja2Templates

from backend.api.samples import ISSUES, STATES, Issue

WEB = Path(__file__).resolve().parents[2] / "web"
templates = Jinja2Templates(directory=WEB / "templates")
router = APIRouter(default_response_class=HTMLResponse)


def asset_url(path: str) -> str:
    """Refresh local browser caches when a template asset changes."""
    revision = (WEB / "static" / path).stat().st_mtime_ns
    return f"/static/{path}?v={revision}"


templates.env.globals["asset_url"] = asset_url


def render(request: Request, page: str, **context: object) -> HTMLResponse:
    return templates.TemplateResponse(
        request=request, name=f"{page}.html",
        context={"issues": ISSUES, "states": STATES, **context},
    )


def find_issue(number: int) -> Issue:
    for issue in ISSUES:
        if issue.number == number:
            return issue
    raise HTTPException(404, "Unknown sample issue")


@router.get("/")
def board(request: Request, q: str = "", beginner: bool = False, free: bool = False,
          clear: bool = False, recent: bool = False, sort: str = "active") -> HTMLResponse:
    rows = [
        i for i in ISSUES
        if q.strip().casefold() in f"#{i.number} {i.title} {i.label}".casefold()
        and (not beginner or i.label == "good first issue")
        and (not free or not i.assigned)
        and (not clear or not i.linked)
        and (not recent or i.days <= 7)
    ]
    rows.sort(key=lambda i: i.title if sort == "title" else i.days)
    partial = request.headers.get("HX-Target") == "results"
    return render(request, "rows" if partial else "board", rows=rows,
                  filtering=bool(q.strip() or beginner or free or clear or recent),
                  removed=request.cookies.get("removed") == "1")


@router.get("/issues/{number}")
def brief(request: Request, number: int, question: str = "") -> HTMLResponse:
    item = find_issue(number)
    page = {"answer": "answer", "brief-body": "trail"}.get(
        request.headers.get("HX-Target", ""), "brief")
    return render(request, page, item=item, question=question)


@router.get("/repositories")
def repositories(request: Request) -> HTMLResponse:
    return render(request, "repositories", removed=request.cookies.get("removed") == "1")


@router.post("/repositories/remove")
def remove(request: Request) -> Response:
    response = (render(request, "index_summary", removed=True)
                if request.headers.get("HX-Request") == "true"
                else RedirectResponse("/repositories", status_code=303))
    response.set_cookie("removed", "1", httponly=True, samesite="strict")
    return response


@router.get("/preview/{kind}")
def preview(request: Request, kind: Literal["index", "analyse"], number: int = 248,
            stage: int = 0, url: str = "", fail: bool = False) -> HTMLResponse:
    item = find_issue(number)
    stages = (("Read snapshot", "Split functions", "Build search index") if kind == "index"
              else ("Read issue", "Rank files", "Match tests"))
    if not 0 <= stage <= len(stages):
        raise HTTPException(404)
    invalid = kind == "index" and not stage and url.rstrip("/") != "https://github.com/brook/streamkit"
    response = render(request, "progress", kind=kind, item=item, stages=stages,
                      stage=stage, invalid=invalid, failed=fail and stage == 1, fail=fail)
    if invalid:
        response.status_code = 422
    elif fail and stage == 1:
        response.status_code = 503
    response.headers["Cache-Control"] = "no-store"
    if kind == "index" and stage == len(stages):
        response.delete_cookie("removed")
    return response


@router.get("/contributions")
def contributions(request: Request) -> HTMLResponse:
    return render(request, "contributions")


@router.post("/contributions/{number}/{state}")
def change_state(request: Request, number: int, state: int) -> Response:
    item = find_issue(number)
    if not 0 <= state < len(STATES):
        raise HTTPException(404)
    response = (render(request, "contribution", issue=item, current=state)
                if request.headers.get("HX-Request") == "true"
                else RedirectResponse("/contributions", status_code=303))
    response.set_cookie(f"issue-{item.number}", str(state), httponly=True, samesite="strict")
    return response


@router.get("/evaluation")
@router.get("/styleguide")
def reference(request: Request) -> HTMLResponse:
    return render(request, request.url.path.strip("/"))
