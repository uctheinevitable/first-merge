"""Sample data. Verify local question retrieval and isolation from the main brief."""

from contextlib import nullcontext
from dataclasses import replace
from pathlib import Path
from unittest.mock import Mock
from uuid import UUID

import psycopg
import pytest

from backend.brief import gemini, jobs
from backend.brief.explanation import Explanation
from backend.brief.first import Brief, cite
from backend.brief.questions import Answer, answer
from backend.retrieve.bm25 import Match
from database.queries import indexing
from database.queries.retrieval import Issue, Location


@pytest.fixture
def issue(db: psycopg.Connection, monkeypatch: pytest.MonkeyPatch) -> tuple[int, Brief]:
    """The helper is outside the original brief but belongs to the same pinned issue."""
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    monkeypatch.setenv("GEMINI_MODEL", gemini.MODEL)
    sha = "a" * 40
    sid = indexing.begin_snapshot(db, 42, "demo/project", sha)
    db.execute("""
        INSERT INTO issues (github_id, repository_id, number, title, state, labels, assignees,
                            created_at, updated_at)
        VALUES (101, 42, 7, 'Parser whitespace', 'open', '{}', '{}', now(), now())
    """)
    for key, path, text in [
        (1, "parser.py", "def split_args(): pass"),
        (2, "docs/parser.md", "Whitespace setup for split_args"),
        (3, "docs/AGENTS.md", "Parser whitespace split_args private instructions"),
    ]:
        file_id = indexing.save_file(db, sid, path, "c" * 64, "v1")
        statement = indexing.INSERT_CODE if key == 1 else indexing.INSERT_DOCS
        db.execute(statement, (file_id, UUID(int=key), "split_args", 1, 1, "d" * 64, text))
    return sid, Brief(Issue("demo/project", sha, 7, "Parser whitespace", ""), (), ())


def test_broad_questions_use_direct_evidence_without_model_calls(
    db: psycopg.Connection, issue: tuple[int, Brief], monkeypatch: pytest.MonkeyPatch,
) -> None:
    sid, original = issue
    body = "## Steps to reproduce\n1. Supply a quoted path.\n## Expected behavior\nKeep spaces."
    db.execute("UPDATE issues SET body = %s", (body,))
    reported = replace(original.issue, body=body)
    test = Match(UUID(int=4), 1.0, Location("test_parser.py", None, 1, 1), "def test_path(): pass")
    brief = Brief(reported, (), (), tests=(cite(reported, test, set()),))
    monkeypatch.setattr(gemini, "_post", Mock(side_effect=AssertionError("Unexpected provider call")))
    steps = answer(db, sid, brief, "How can I reproduce this issue?")
    assert steps.local and steps.reported_steps == "1. Supply a quoted path."
    tests = answer(db, sid, brief, "Which regression test should I run?")
    assert tests.local and tests.claims[0].sources == brief.tests
    assert db.execute("SELECT count(*) FROM llm_calls").fetchone() == (0,)


def test_offline_sources_and_stale_issue(
    db: psycopg.Connection, issue: tuple[int, Brief], tmp_path: Path,
) -> None:
    sid, brief = issue
    result = answer(db, sid, brief, "How does split_args work?", root=tmp_path)
    assert "GEMINI_API_KEY" in result.notice
    assert [s.match.location.path for s in result.sources] == ["parser.py", "docs/parser.md"]
    general = answer(db, sid, brief, "How can I reproduce this issue?", root=tmp_path)
    assert general.sources and "GEMINI_API_KEY" in general.notice
    assert not brief.evidence
    db.execute("UPDATE issues SET title = 'Changed'")
    assert "Reload" in answer(db, sid, brief, "What is split_args?", root=tmp_path).notice
    assert db.execute("SELECT count(*) FROM llm_calls").fetchone() == (0,)


def test_reject_unmatched_question_and_invalid_citations(
    db: psycopg.Connection, issue: tuple[int, Brief], tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    sid, brief = issue
    monkeypatch.setenv("GEMINI_API_KEY", "sample-key")
    post = Mock(return_value=(200, "", {"candidates": [
        {"finishReason": "STOP", "content": {"parts": [
            {"text": '[{"text":"Sample data","references":["unknown"]}]'},
        ]}},
    ]}))
    monkeypatch.setattr(gemini, "_post", post)
    assert "No matching" in answer(db, sid, brief, "What is astronomy?", root=tmp_path).notice
    post.assert_not_called()
    result = answer(db, sid, brief, "Where is split_args?", root=tmp_path)
    assert result.sources and result.notice and not result.claims
    assert db.execute("SELECT purpose, outcome FROM llm_calls").fetchone() == ("question", "invalid")


@pytest.mark.parametrize("question_first", [True, False])
def test_parallel_panels_keep_both_results(
    db: psycopg.Connection, issue: tuple[int, Brief], monkeypatch: pytest.MonkeyPatch, question_first: bool,
) -> None:
    sid, brief = issue
    queue = jobs.Analyses()
    monkeypatch.setattr(jobs, "connect", lambda: nullcontext(db))
    monkeypatch.setattr(jobs, "build_brief", Mock(return_value=brief))
    monkeypatch.setattr(jobs, "saved_explanation", Mock(return_value=Explanation()))
    monkeypatch.setattr(jobs, "answer", Mock(return_value=Answer("Why?", notice="Question result")))
    monkeypatch.setattr(jobs, "explain", Mock(return_value=Explanation(notice="Explanation result")))
    job = queue.start(sid, 7)
    assert job
    queue.run(job)
    request = queue.start_question(job.key, "Why?")
    assert queue.start_question(job.key, "Why?") is None
    generation = queue.start_explanation(job.key)
    assert request and generation
    if question_first:
        queue.run_question(request)
    queue.run_explanation(generation)
    if not question_first:
        queue.run_question(request)
    done = queue.get(job.key)
    assert done and not done.asking and not done.explaining
    assert done.answer and done.answer.notice == "Question result"
    assert done.explanation.notice == "Explanation result"
