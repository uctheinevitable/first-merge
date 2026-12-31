"""Sample data only. Cache and cost checks use the rollback-only PostgreSQL fixture."""

from dataclasses import replace
from decimal import Decimal
from uuid import UUID

import psycopg
import pytest

from backend.brief import cache
from backend.brief.first import Brief, cite
from backend.retrieve.bm25 import Match
from database.queries import accounting, briefs, indexing
from database.queries.retrieval import Issue, Location


MODEL = "gemini-3.5-flash-lite"


@pytest.fixture
def sample(db: psycopg.Connection) -> tuple[int, Brief]:
    issue = Issue("demo/project", "a" * 40, 7, "Sample data", "")
    sid = indexing.begin_snapshot(db, 42, issue.repository, issue.commit_sha)
    db.execute("""
        INSERT INTO issues (github_id, repository_id, number, title, state, labels, assignees,
                            created_at, updated_at)
        VALUES (101, 42, 7, 'Sample data', 'open', '{}', '{}', now(), now())
    """)
    hit = Match(UUID(int=1), 1.0, Location("main.py", "parse", 1, 1), "def parse(): pass")
    return sid, Brief(issue, (cite(issue, hit, set()),), ())


def test_only_one_owner_then_hit(db: psycopg.Connection, sample: tuple[int, Brief]) -> None:
    sid, brief = sample
    owner = cache.acquire(db, sid, brief, MODEL, "v1")
    assert owner.token and owner.explanation is None
    busy = cache.acquire(db, sid, brief, MODEL, "v1")
    assert busy.token is None and busy.explanation is None
    claims = [{"text": "Sample data", "references": [brief.code[0].evidence_id]}]
    cache.publish(db, owner, brief, claims)
    hit = cache.acquire(db, sid, brief, MODEL, "v1")
    assert hit.explanation == claims and hit.token is None
    assert accounting.usage(db, hit.brief_id).attempts == 0
    assert cache.acquire(db, sid, brief, MODEL, "v2").token
    assert cache.acquire(db, sid, brief, "other", "v1").token
    assert cache.acquire(db, sid, replace(brief, code=()), MODEL, "v1").token
    db.execute("UPDATE issues SET body = 'Edited'")
    with pytest.raises(ValueError, match="changed"):
        cache.acquire(db, sid, brief, MODEL, "v1")
    edited = replace(brief, issue=replace(brief.issue, body="Edited"))
    assert cache.acquire(db, sid, edited, MODEL, "v1").token


def test_failed_validation_and_expired_owner(db: psycopg.Connection, sample: tuple[int, Brief]) -> None:
    sid, brief = sample
    slot = cache.acquire(db, sid, brief, MODEL, "v1")
    with pytest.raises(ValueError, match="Unknown"):
        cache.publish(db, slot, brief, [{"text": "Sample data", "references": ["unknown"]}])
    retry = cache.acquire(db, sid, brief, MODEL, "v1")
    assert retry.token and retry.token != slot.token
    db.execute("UPDATE briefs SET reserved_until = now() - interval '1 minute'")
    replacement = cache.acquire(db, sid, brief, MODEL, "v1")
    assert replacement.token and replacement.token != retry.token
    with pytest.raises(ValueError, match="owned"):
        briefs.finish(db, retry, None)
    with pytest.raises(ValueError, match="evidence changed"):
        cache.publish(db, replacement, replace(brief, code=()), [])


def test_call_cost_retry_and_unknown_usage(db: psycopg.Connection, sample: tuple[int, Brief]) -> None:
    sid, brief = sample
    key = cache.acquire(db, sid, brief, MODEL, "v1").brief_id
    first = accounting.begin(db, MODEL, brief_id=key)
    assert accounting.usage(db, key).latency_ms is None
    accounting.finish(db, first, "invalid", 120, response_model=MODEL, input_tokens=1000, output_tokens=100)
    assert accounting.usage(db, key) == accounting.Usage(1, 1000, 100, 120, Decimal("0.00055"), "USD")
    with pytest.raises(ValueError, match="finalized"):
        accounting.finish(db, first, "failed", 99)
    second = accounting.begin(db, MODEL, brief_id=key)
    accounting.finish(db, second, "rate_limited", 30)
    third = accounting.begin(db, MODEL, brief_id=key)
    accounting.finish(db, third, "success", 100, input_tokens=12, output_tokens=0)
    assert accounting.usage(db, key) == accounting.Usage(3, None, None, 250, None, "USD")
    assert db.execute("SELECT input_tokens, output_tokens, estimated_cost FROM llm_calls WHERE id = %s",
                      (second,)).fetchone() == (None, None, None)


def test_unknown_price_and_separate_purposes(db: psycopg.Connection, sample: tuple[int, Brief]) -> None:
    sid, brief = sample
    key = cache.acquire(db, sid, brief, MODEL, "v1").brief_id
    call = accounting.begin(db, MODEL, brief_id=key, purpose="question")
    accounting.finish(db, call, "success", 50, response_model="unpriced", input_tokens=1, output_tokens=2)
    assert accounting.usage(db, key).attempts == 0
    assert accounting.usage(db, key, "question") == accounting.Usage(1, 1, 2, 50, None, None)
    db.execute("DELETE FROM repositories WHERE github_id = 42")
    assert db.execute("SELECT brief_id, response_model FROM llm_calls").fetchone() == (None, "unpriced")


def test_cost_report_weights_versions_instead_of_attempts(
    db: psycopg.Connection, sample: tuple[int, Brief],
) -> None:
    sid, brief = sample
    claims = [{"text": "Sample data", "references": [brief.code[0].evidence_id]}]
    first = cache.acquire(db, sid, brief, MODEL, "v1")
    second = cache.acquire(db, sid, brief, MODEL, "v2")
    call = accounting.begin(db, MODEL, brief_id=first.brief_id)
    accounting.finish(db, call, "success", 150, input_tokens=1000, output_tokens=100)
    cache.publish(db, first, brief, claims)
    retry = accounting.begin(db, MODEL, brief_id=second.brief_id)
    accounting.finish(db, retry, "invalid", 50, input_tokens=1000, output_tokens=0)
    last = accounting.begin(db, MODEL, brief_id=second.brief_id)
    accounting.finish(db, last, "success", 200, input_tokens=2000, output_tokens=0)
    cache.publish(db, second, brief, claims)
    assert cache.acquire(db, sid, brief, MODEL, "v2").explanation == claims
    question = accounting.begin(db, MODEL, brief_id=first.brief_id, purpose="question")
    accounting.finish(db, question, "success", 999, input_tokens=50, output_tokens=50)
    probe = accounting.begin(db, MODEL, brief_id=None)
    accounting.finish(db, probe, "success", 999, input_tokens=50, output_tokens=50)
    pending = cache.acquire(db, sid, brief, MODEL, "v3")
    accounting.begin(db, MODEL, brief_id=pending.brief_id)
    result = accounting.report(db)
    assert (result.completed, result.attempts, result.priced, result.timed) == (2, 3, 2, 2)
    assert result.price_label == "USD 0.000725" and result.mean_ms == Decimal("200")
    assert (result.question_attempts, result.other_attempts, result.pending) == (1, 2, 1)


def test_missing_usage_excludes_price_but_preserves_latency(
    db: psycopg.Connection, sample: tuple[int, Brief],
) -> None:
    sid, brief = sample
    slot = cache.acquire(db, sid, brief, MODEL, "v1")
    limited = accounting.begin(db, MODEL, brief_id=slot.brief_id)
    accounting.finish(db, limited, "rate_limited", 30)
    success = accounting.begin(db, MODEL, brief_id=slot.brief_id)
    accounting.finish(db, success, "success", 120, input_tokens=12, output_tokens=9)
    cache.publish(db, slot, brief, [{"text": "Sample data", "references": [brief.code[0].evidence_id]}])
    report = accounting.report(db)
    assert report.mean_cost is None and report.priced == 0 and report.unknown_cost == 1
    assert report.timed == 1 and report.mean_ms == 150
    db.execute("DELETE FROM repositories WHERE github_id = 42")
    detached = accounting.report(db)
    assert detached.completed == 0 and detached.other_attempts == 2
    assert detached.mean_ms is None and detached.mean_cost is None
