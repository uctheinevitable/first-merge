"""Real issue briefs. Sample routes remain available in the style guide."""

import re
from urllib.parse import parse_qs

import psycopg
from fastapi import APIRouter, BackgroundTasks, HTTPException, Request
from fastapi.responses import HTMLResponse

from backend.api.pages import render
from backend.brief.jobs import Analyses
from backend.brief.questions import validate_question
from database.connection import connect
from database.queries.retrieval import latest_snapshot


router = APIRouter(default_response_class=HTMLResponse)
analyses = Analyses()


@router.get("/brief/{owner}/{repo}/{number}")
def analyse(
    request: Request, owner: str, repo: str, number: int, tasks: BackgroundTasks
) -> HTMLResponse:
    if (not re.fullmatch(r"[A-Za-z0-9-]+", owner)
            or not re.fullmatch(r"[A-Za-z0-9_.-]+", repo) or repo in {".", ".."}):
        raise HTTPException(404)
    repository = f"{owner}/{repo}"
    title = f"Issue #{number}"
    status, error, job, needs_index = 200, "", None, False
    try:
        with connect() as conn:
            row = latest_snapshot(conn, repository, number)
    except (psycopg.Error, ValueError):
        status, error = 503, "Cannot read issues. Check PostgreSQL and retry."
    else:
        if row is None:
            status, error = 404, "This issue is no longer in the open issue cache. Refresh the repository."
        else:
            title, snapshot_id = row
            if snapshot_id is None:
                needs_index = True
            else:
                job = analyses.start(snapshot_id, number)
                if job is None:
                    status, error = 409, "Another analysis is running. Retry when it finishes."
                else:
                    tasks.add_task(analyses.run, job)
    response = render(request, "analysis", live_brief=True, repository=repository,
                      number=number, title=title, job=job, error=error, needs_index=needs_index)
    response.status_code = status
    response.headers["Cache-Control"] = "no-store"
    return response


@router.get("/analysis/{key}")
def status(request: Request, key: str) -> HTMLResponse:
    job = analyses.get(key)
    error = job.error if job else "This analysis expired. Retry to rebuild the brief."
    response = render(request, "analysis_status", job=job, error=error)
    response.status_code = 410 if not job else 503 if error else 200
    response.headers["Cache-Control"] = "no-store"
    return response


@router.api_route("/analysis/{key}/explanation", methods=["GET", "POST"])
def explanation_panel(request: Request, key: str, tasks: BackgroundTasks) -> HTMLResponse:
    """Only a deliberate POST may spend quota. Polls read the existing job."""
    pending = analyses.start_explanation(key) if request.method == "POST" else None
    if pending:
        tasks.add_task(analyses.run_explanation, pending)
    job = pending or analyses.get(key)
    response = render(request, "explanation", job=job)
    if not job or not job.result:
        response.status_code = 410
    response.headers["Cache-Control"] = "no-store"
    return response


@router.api_route("/analysis/{key}/question", methods=["GET", "POST"])
async def question_panel(request: Request, key: str, tasks: BackgroundTasks) -> HTMLResponse:
    """Keep user text out of URLs. A poll must never start a model call."""
    job = analyses.get(key)
    error = ""
    if request.method == "POST" and job and job.result:
        if (request.headers.get("HX-Request") != "true"
                or request.headers.get("Sec-Fetch-Site", "same-origin") != "same-origin"):
            raise HTTPException(403, "Use the local issue panel.")
        body = await request.body()
        try:
            fields = parse_qs(body.decode(), max_num_fields=2, errors="strict") if len(body) <= 2048 else {}
            values = fields.get("question", [])
            question = validate_question(values[0] if len(values) == 1 else "")
        except ValueError:
            error = "Enter a question of 1–160 characters on one line."
        else:
            pending = analyses.start_question(key, question)
            if pending:
                tasks.add_task(analyses.run_question, pending)
            job = pending or analyses.get(key)
    response = render(request, "question", job=job, error=error)
    response.status_code = 410 if not job or not job.result else 422 if error else 200
    response.headers["Cache-Control"] = "no-store"
    return response
