"""Assemble the local application and expose the database health check."""

import psycopg
from fastapi import FastAPI, Request
from fastapi.responses import HTMLResponse
from fastapi.staticfiles import StaticFiles

from backend.api.pages import WEB, router, templates
from backend.api.briefs import router as brief_router
from backend.api.contributions import router as contribution_router
from backend.api.repositories import router as repository_router
from database.connection import server_version

app = FastAPI(title="FirstMerge")
app.mount("/static", StaticFiles(directory=WEB / "static"), name="static")
app.include_router(router)
app.include_router(brief_router)
app.include_router(contribution_router)
app.include_router(repository_router)


@app.get("/health", response_class=HTMLResponse)
def health(request: Request) -> HTMLResponse:
    """Keep the health page available while PostgreSQL is offline."""
    try:
        server_version()
        connected = True
    except (psycopg.Error, ValueError):
        connected = False
    return templates.TemplateResponse(
        request=request,
        name="health.html",
        context={"connected": connected},
        status_code=200 if connected else 503,
    )
