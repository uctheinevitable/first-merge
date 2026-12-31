"""Render full pages and small HTMX responses."""

from pathlib import Path

import psycopg
from fastapi import APIRouter, HTTPException, Request
from fastapi.responses import HTMLResponse, RedirectResponse
from starlette.responses import Response
from fastapi.templating import Jinja2Templates

from backend.api import evaluation
from backend.api.samples import ISSUES, Issue
from database.queries import board as board_query
from database.queries.contributions import STATES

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
          clear: bool = False, recent: bool = False, sort: str = "active",
          repo: str = "") -> HTMLResponse:
    partial = request.headers.get("HX-Target") == "results"
    page = "rows" if partial else "board"
    try:
        rows = board_query.open_issues(q.strip(), beginner, free, recent, sort, repo)
    except psycopg.Error:
        response = render(request, page, rows=[], repo=repo, unavailable=True)
        response.status_code = 503
        return response
    unknown = sum(issue.linked is None for issue in rows) if clear else 0
    if clear:
        rows = [issue for issue in rows if issue.linked is False]
    return render(request, page, rows=rows, repo=repo, unknown=unknown,
                  filtering=bool(repo or q.strip() or beginner or free or clear or recent))


@router.get("/issues/{number}")
def brief(request: Request, number: int, question: str = "") -> HTMLResponse:
    item = find_issue(number)
    page = {"answer": "answer", "brief-body": "trail"}.get(
        request.headers.get("HX-Target", ""), "brief")
    return render(request, page, item=item, question=question)


@router.get("/preview/analyse")
def preview(request: Request, number: int = 248,
            stage: int = 0, fail: bool = False) -> HTMLResponse:
    item = find_issue(number)
    stages = ("Read issue", "Rank files", "Match tests")
    if not 0 <= stage <= len(stages):
        raise HTTPException(404)
    response = render(request, "progress", item=item, stages=stages,
                      stage=stage, failed=fail and stage == 1, fail=fail)
    if fail and stage == 1:
        response.status_code = 503
    response.headers["Cache-Control"] = "no-store"
    return response


@router.get("/preview/contributions")
def contributions(request: Request) -> HTMLResponse:
    """Keep sample cookies isolated from the PostgreSQL tracker."""
    return render(request, "contributions", preview=True)


@router.post("/preview/contributions/{number}/{state}")
def change_state(request: Request, number: int, state: int) -> Response:
    item = find_issue(number)
    if not 0 <= state < len(STATES):
        raise HTTPException(404)
    response = (render(request, "contribution", issue=item, current=state, preview=True)
                if request.headers.get("HX-Request") == "true"
                else RedirectResponse("/preview/contributions", status_code=303))
    response.set_cookie(f"issue-{item.number}", str(state), httponly=True, samesite="strict")
    return response


@router.get("/evaluation")
def evaluation_page(request: Request, outcome: str = "all", page: int = 1) -> HTMLResponse:
    if outcome not in evaluation.FILTERS or page < 1:
        raise HTTPException(404, "Unknown evaluation filter or page")
    try:
        context = evaluation.dashboard(outcome, page)
    except psycopg.Error:
        response = render(request, "evaluation", unavailable=True)
        response.status_code = 503
        return response
    return render(request, "evaluation", **context)


@router.get("/styleguide")
def reference(request: Request) -> HTMLResponse:
    return render(request, request.url.path.strip("/"))
