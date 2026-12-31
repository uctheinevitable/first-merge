"""Bounded, in-process analysis for the local single-worker app."""

from dataclasses import dataclass, replace
import logging
from threading import Lock
from uuid import uuid4

import psycopg

from backend.brief.explanation import Explanation, explain, saved_explanation
from backend.brief.first import Brief, build_brief
from backend.brief.questions import Answer, answer
from database.connection import connect
from database.queries.briefs import in_progress
from database.queries.contributions import Tracking, tracking


@dataclass(frozen=True)
class Analysis:
    key: str
    snapshot_id: int
    number: int
    stage: str = "Reading the cached issue"
    result: Brief | None = None
    error: str = ""
    explanation: Explanation = Explanation()
    explaining: bool = False
    active: bool = False
    answer: Answer | None = None
    asking: bool = False
    tracker: Tracking | None = None


class Analyses:
    """Keep local results accessible while an optional explanation runs."""

    def __init__(self) -> None:
        self._lock = Lock()
        self._jobs: dict[str, Analysis] = {}

    def start(self, snapshot_id: int, number: int) -> Analysis | None:
        with self._lock:
            if any(not job.result and not job.error for job in self._jobs.values()):
                return None
            # Keep recent results available to tabs that have not polled yet.
            if len(self._jobs) >= 4:
                oldest = next((key for key, job in self._jobs.items()
                               if not job.explaining and not job.asking), None)
                if oldest is None:
                    return None
                del self._jobs[oldest]
            job = Analysis(uuid4().hex, snapshot_id, number)
            self._jobs[job.key] = job
            return job

    def get(self, key: str) -> Analysis | None:
        with self._lock:
            return self._jobs.get(key)

    def _save(self, job: Analysis) -> None:
        with self._lock:
            self._jobs[job.key] = job

    def start_explanation(self, key: str) -> Analysis | None:
        """Ignore duplicate submissions while a worker owns this panel."""
        with self._lock:
            job = self._jobs.get(key)
            if (not job or not job.result or job.explaining or not job.explanation.can_generate
                    or (job.explanation.claims and not job.explanation.earlier)):
                return None
            pending = replace(job, explaining=True)
            self._jobs[key] = pending
            return pending

    def run_explanation(self, job: Analysis) -> None:
        """Never replace the local patch trail with a provider error."""
        assert job.result is not None
        try:
            with connect() as conn:
                result = explain(conn, job.snapshot_id, job.result)
        except Exception as exc:
            logging.error("Explanation failed (%s)", type(exc).__name__)
            result = Explanation(notice="Explanation unavailable. Check your connection and retry.")
        # Both panels can finish in either order. Merge into the newest state.
        with self._lock:
            self._jobs[job.key] = replace(self._jobs[job.key], explaining=False, explanation=result)

    def start_question(self, key: str, question: str) -> Analysis | None:
        """Keep one pending question per tab. Repeated submissions share its answer."""
        with self._lock:
            job = self._jobs.get(key)
            if not job or not job.result or job.asking:
                return None
            if job.answer and job.answer.claims and job.answer.question == question:
                return None
            pending = replace(job, asking=True, answer=Answer(question))
            self._jobs[key] = pending
            return pending

    def run_question(self, job: Analysis) -> None:
        """Keep a question failure local to the side panel."""
        assert job.result and job.answer
        try:
            with connect() as conn:
                result = answer(conn, job.snapshot_id, job.result, job.answer.question)
        except Exception as exc:
            logging.error("Question failed (%s)", type(exc).__name__)
            result = Answer(job.answer.question, notice="Question unavailable. Check the index and retry.")
        with self._lock:
            self._jobs[job.key] = replace(self._jobs[job.key], asking=False, answer=result)

    def run(self, job: Analysis) -> None:
        def progress(stage: str) -> None:
            self._save(replace(job, stage=stage))

        try:
            with connect() as conn:
                result = build_brief(conn, job.snapshot_id, job.number, progress=progress)
                active = in_progress(conn, job.snapshot_id, job.number)
                tracker = tracking(conn, job.snapshot_id, job.number)
                explanation = saved_explanation(conn, job.snapshot_id, result)
            finished = replace(job, result=result, explanation=explanation, active=active,
                               tracker=tracker)
        except psycopg.Error:
            finished = replace(job, error="Check PostgreSQL and retry.")
        except Exception as exc:
            logging.error("Brief generation failed (%s)", type(exc).__name__)
            finished = replace(job, error="Analysis stopped. Refresh issues and check the snapshot.")
        self._save(finished)
