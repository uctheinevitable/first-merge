"""Sample data only. The shared fixture rolls back every PostgreSQL test."""

from dataclasses import replace
from uuid import UUID

import psycopg
import pytest

from database.migrate import migrate
from database.queries.evaluation import Prediction, finish_run, save_result, start_run
from ml.data.split import Instance


ISSUE = Instance("sample/project", "sample__project-1", "a" * 40)
MATCH = Prediction(UUID(int=1), "src/a.py", 2, 9, 0.8)
OTHER = Prediction(UUID(int=2), "src/b.py", 1, 5, 0.9)


def trial(db: psycopg.Connection, count: int = 1) -> int:
    return start_run(
        db, method="bm25", dataset="Sample data", dataset_revision="b" * 40,
        split_name="validation", manifest_sha256="c" * 64, seed=42,
        expected_count=count, settings={"depth": 50}, hardware={"device": "cpu"},
    )


def test_repeat_migration_and_rankings(db: psycopg.Connection) -> None:
    assert migrate(db) == 0
    run = trial(db)
    save_result(db, run, ISSUE, targets=(MATCH.path, MATCH.path, "missing.py"),
                candidates=(OTHER, MATCH), final=(MATCH, OTHER), latency_ms=12.5)
    finish_run(db, run)
    assert db.execute("""
        SELECT status, settings->>'depth', finished_at IS NOT NULL FROM evaluation_runs
    """).fetchone() == ("completed", "50", True)
    assert db.execute("""
        SELECT cardinality(target_paths), hits_at_5, candidate_hits_at_50, first_rank, latency_ms
        FROM evaluation_results
    """).fetchone() == (2, 1, 1, 1, 12.5)
    assert db.execute("""
        SELECT stage, position FROM retrieval_predictions WHERE chunk_id = %s ORDER BY stage
    """, (MATCH.chunk_id,)).fetchall() == [("candidate", 2), ("final", 1)]


def test_miss_exclusion_and_error(db: psycopg.Connection) -> None:
    run = trial(db, 3)
    save_result(db, run, ISSUE, targets=(MATCH.path,), latency_ms=0)
    save_result(db, run, replace(ISSUE, instance_id="second"), targets=())
    save_result(db, run, replace(ISSUE, instance_id="third"), targets=(), error="Patch error")
    finish_run(db, run)
    assert db.execute("""
        SELECT outcome, hits_at_5, first_rank, latency_ms FROM evaluation_results ORDER BY id
    """).fetchall() == [
        ("scored", 0, None, 0), ("no_target", None, None, None), ("error", None, None, None),
    ]


def test_duplicate_instance_is_scoped_to_run(db: psycopg.Connection) -> None:
    run = trial(db, 2)
    save_result(db, run, ISSUE, targets=())
    with pytest.raises(psycopg.errors.UniqueViolation):
        save_result(db, run, ISSUE, targets=())
    save_result(db, trial(db), ISSUE, targets=())


def test_prediction_failure_rolls_back_entire_issue(db: psycopg.Connection) -> None:
    run = trial(db)
    with pytest.raises(psycopg.errors.CheckViolation):
        save_result(db, run, ISSUE, targets=(MATCH.path,), candidates=(MATCH,),
                    final=(replace(MATCH, end_line=1),), latency_ms=4)
    assert db.execute("SELECT count(*) FROM evaluation_results").fetchone() == (0,)
    assert db.execute("SELECT count(*) FROM retrieval_predictions").fetchone() == (0,)
    save_result(db, run, ISSUE, targets=(MATCH.path,), latency_ms=4)


def test_incomplete_and_closed_runs(db: psycopg.Connection) -> None:
    run = trial(db)
    with pytest.raises(ValueError, match="missing results"):
        finish_run(db, run)
    finish_run(db, run, failed=True)
    with pytest.raises(ValueError, match="closed"):
        save_result(db, run, ISSUE, targets=())


def test_invalid_hit_count_rejected_by_postgres(db: psycopg.Connection) -> None:
    save_result(db, trial(db), ISSUE, targets=(MATCH.path,), latency_ms=1)
    with pytest.raises(psycopg.errors.CheckViolation), db.transaction():
        db.execute("UPDATE evaluation_results SET hits_at_5 = 2, first_rank = 1")


def test_deleting_run_removes_only_its_evidence(db: psycopg.Connection) -> None:
    first, second = trial(db), trial(db)
    for run in (first, second):
        save_result(db, run, ISSUE, targets=(MATCH.path,), candidates=(MATCH,),
                    final=(MATCH,), latency_ms=3)
    db.execute("DELETE FROM evaluation_runs WHERE id = %s", (first,))
    assert db.execute("""
        SELECT r.run_id, count(*) FROM evaluation_results r
        JOIN retrieval_predictions p ON p.result_id = r.id GROUP BY r.run_id
    """).fetchall() == [(second, 2)]
