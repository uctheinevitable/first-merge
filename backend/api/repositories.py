"""Repository form and HTMX progress fragments."""

import re
from urllib.parse import parse_qs

from fastapi import APIRouter, BackgroundTasks, HTTPException, Request
from fastapi.responses import HTMLResponse
import psycopg

from backend.api.pages import render
from backend.ingest.jobs import Imports
from database.queries.repositories import summaries

router = APIRouter(prefix="/repositories", default_response_class=HTMLResponse)
imports = Imports()


def require_htmx(request: Request) -> None:
    if (request.headers.get("HX-Request") != "true"
            or request.headers.get("Sec-Fetch-Site", "same-origin") != "same-origin"):
        raise HTTPException(403, "Use the local repository form.")


def summary(request: Request, page: str, **context: object) -> HTMLResponse:
    try:
        rows = summaries()
    except psycopg.Error:
        rows = []
        context["summary_error"] = "Cannot load the index. Check PostgreSQL and reload."
    return render(request, page, repositories=rows, **context)


@router.get("")
def repositories(request: Request) -> HTMLResponse:
    current = imports.current()
    job = current if current and current.running else None
    return summary(request, "repositories", job=job)


@router.post("")
async def add(request: Request, background: BackgroundTasks) -> HTMLResponse:
    require_htmx(request)
    # HTMX sends a single URL-encoded field. No multipart dependency is needed.
    body = await request.body()
    fields = parse_qs(body.decode("utf-8", errors="replace")) if len(body) <= 1024 else {}
    url = fields.get("url", [""])[0].strip()
    match = re.fullmatch(
        r"https://github\.com/([a-z0-9-]{1,39}/[a-z0-9_.-]{1,100})/?",
        url, re.IGNORECASE | re.ASCII,
    )
    if not match or match[1].split("/")[-1] in {".", ".."}:
        response = render(request, "import_status", invalid=True)
        response.status_code = 422
        return response
    job = imports.start(match[1])
    if not job:
        response = render(request, "import_status", error="An import is running. Retry when it finishes.")
        response.status_code = 409
        return response
    background.add_task(imports.run, job)
    return render(request, "import_status", job=job)


@router.get("/jobs/{key}")
def status(request: Request, key: str) -> HTMLResponse:
    job = imports.current()
    if not job or job.key != key:
        response = render(request, "import_status", error="Import status expired. Retry to check the cache.")
    elif job.result:
        response = summary(request, "import_status", job=job, restored=True)
    else:
        response = render(request, "import_status", job=job, error=job.error)
    response.headers["Cache-Control"] = "no-store"
    return response


@router.post("/{repository_id}/remove")
def remove(request: Request, repository_id: int) -> HTMLResponse:
    require_htmx(request)
    try:
        if not imports.remove(repository_id):
            return summary(request, "index_summary", summary_error="Wait for the import to finish before deleting.")
    except psycopg.Error:
        return summary(request, "index_summary", summary_error="Could not delete the local index. Retry.")
    return summary(request, "index_summary")
