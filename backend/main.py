from pathlib import Path

import psycopg
from fastapi import FastAPI, Request
from fastapi.responses import HTMLResponse
from fastapi.templating import Jinja2Templates

from database.connection import server_version

app = FastAPI(title="FirstMerge")
templates = Jinja2Templates(directory=Path(__file__).resolve().parents[1] / "web/templates")


@app.get("/health", response_class=HTMLResponse)
def health(request: Request) -> HTMLResponse:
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
