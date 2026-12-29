"""Bounded, in-process analysis for the local single-worker app."""

from dataclasses import dataclass, replace
import logging
from threading import Lock
from uuid import uuid4

import psycopg

from backend.brief.first import Brief, build_brief
from database.connection import connect


@dataclass(frozen=True)
class Analysis:
    key: str
    snapshot_id: int
    number: int
    stage: str = "Reading the cached issue"
    result: Brief | None = None
    error: str = ""


class Analyses:
    def __init__(self) -> None:
        self._lock = Lock()
        self._jobs: dict[str, Analysis] = {}

    def start(self, snapshot_id: int, number: int) -> Analysis | None:
        with self._lock:
            if any(not job.result and not job.error for job in self._jobs.values()):
                return None
            # Keep recent results available to tabs that have not polled yet.
            if len(self._jobs) >= 4:
                del self._jobs[next(iter(self._jobs))]
            job = Analysis(uuid4().hex, snapshot_id, number)
            self._jobs[job.key] = job
            return job

    def get(self, key: str) -> Analysis | None:
        with self._lock:
            return self._jobs.get(key)

    def _save(self, job: Analysis) -> None:
        with self._lock:
            self._jobs[job.key] = job

    def run(self, job: Analysis) -> None:
        def progress(stage: str) -> None:
            self._save(replace(job, stage=stage))

        try:
            with connect() as conn:
                result = build_brief(conn, job.snapshot_id, job.number, progress=progress)
            finished = replace(job, result=result)
        except psycopg.Error:
            finished = replace(job, error="Check PostgreSQL and retry.")
        except Exception as exc:
            logging.error("Brief generation failed (%s)", type(exc).__name__)
            finished = replace(job, error="Analysis stopped. Refresh issues and check the snapshot.")
        self._save(finished)
