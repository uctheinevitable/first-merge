"""Manual contribution tracking for the local workspace. No GitHub writes."""

import psycopg
from fastapi import APIRouter, Request
from fastapi.responses import HTMLResponse

from backend.api.pages import render
from backend.api.repositories import require_htmx
from database.connection import connect
from database.queries import contributions as sql


router = APIRouter(prefix="/contributions", default_response_class=HTMLResponse)


def _error(request: Request, message: str, status: int) -> HTMLResponse:
    """Return a useful replacement fragment even when saving a stage fails."""
    response = render(request, "tracking", error=message)
    response.status_code = status
    return response


@router.get("")
def dashboard(request: Request) -> HTMLResponse:
    """Read the live tracker independently of the sample issue preview."""
    try:
        with connect() as conn:
            items = sql.listing(conn)
    except psycopg.Error:
        response = render(request, "contributions", unavailable=True)
        response.status_code = 503
        return response
    return render(request, "contributions", items=items)


@router.post("/track/{issue_id}")
def start(request: Request, issue_id: int) -> HTMLResponse:
    """Start at Exploring, or link to the existing stage after a repeated click."""
    require_htmx(request)
    try:
        with connect() as conn:
            tracker = sql.start(conn, issue_id)
    except psycopg.Error:
        return _error(request, "Could not track this issue. Check PostgreSQL and reload.", 503)
    if not tracker:
        return _error(request, "This issue is no longer open in the cache. Refresh the repository.", 404)
    return render(request, "tracking", tracker=tracker)


@router.post("/{issue_id}/stage/{stage}")
def update(request: Request, issue_id: int, stage: int) -> HTMLResponse:
    """Replace just the updated issue card, including its saved history."""
    require_htmx(request)
    if not 0 <= stage < len(sql.STATES):
        return _error(request, "Unknown stage. Reload the tracker and select a listed stage.", 422)
    try:
        with connect() as conn:
            item = sql.change(conn, issue_id, stage)
    except psycopg.Error:
        return _error(request, "Could not save the stage. Check PostgreSQL and reload.", 503)
    if not item:
        return _error(request, "Track this issue from its brief first.", 404)
    return render(request, "contribution", issue=item, current=item.stage)
