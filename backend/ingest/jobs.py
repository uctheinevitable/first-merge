"""One active import for the single-process local app."""

from dataclasses import dataclass, replace
import logging
from threading import Lock
from uuid import uuid4

import psycopg

from backend.ingest.github import GitHubError
from backend.ingest.sync import SyncResult, sync_issues
from database.connection import connect
from database.queries.repositories import remove_local


@dataclass(frozen=True)
class Job:
    key: str
    name: str
    stage: str = "Connecting to PostgreSQL"
    result: SyncResult | None = None
    error: str = ""

    @property
    def running(self) -> bool:
        return self.result is None and not self.error


class Imports:
    def __init__(self) -> None:
        self._lock = Lock()
        self._job: Job | None = None

    def current(self) -> Job | None:
        with self._lock:
            return self._job

    def start(self, name: str) -> Job | None:
        with self._lock:
            if self._job and self._job.running:
                return None
            self._job = Job(uuid4().hex, name)
            return self._job

    def remove(self, repository_id: int) -> bool:
        with self._lock:
            if self._job and self._job.running:
                return False
            remove_local(repository_id)
            self._job = None
            return True

    def run(self, job: Job) -> None:
        def progress(stage: str) -> None:
            with self._lock:
                self._job = replace(job, stage=stage)

        try:
            with connect() as conn:
                result = sync_issues(conn, job.name, progress=progress)
            finished = replace(job, result=result)
        except GitHubError as exc:
            finished = replace(job, error=str(exc))
        except psycopg.Error:
            finished = replace(job, error="Check your PostgreSQL connection and migrations.")
        except Exception as exc:
            logging.error("Repository import failed (%s)", type(exc).__name__)
            finished = replace(job, error="Import interrupted. Please retry.")
        with self._lock:
            self._job = finished
