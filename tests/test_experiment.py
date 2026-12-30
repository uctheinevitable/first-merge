"""Sample data for vector experiment recovery in rollback-only PostgreSQL fixtures."""

from dataclasses import replace
from unittest.mock import Mock
from uuid import UUID

import psycopg
import pytest
import torch

from backend.index.embeddings import BGE, JINA
from backend.retrieve.bm25 import Match
from backend.retrieve.reranker import ScoredPair
from database.queries import experiments as sql
from database.queries.evaluation import Prediction
from database.queries.retrieval import Location
from ml.data.history import Case
from ml.data.patches import Change
from ml.data.split import Instance
from ml.eval.checkpoints import execute, keyword_settings, settings
from ml.eval.chunking import Evidence, compare, paired_intervals
from ml.eval.confidence import analyze as analyze_confidence
from ml.eval.dense_harness import PassageStats, Trial
from ml.eval.embedding_comparison import compare as compare_embeddings
from ml.eval.metrics import IssueScore
from ml.eval.report import report
from ml.eval.rerank_analysis import analyze, diagnose
from ml.eval.rerank_validation import rerank, with_reranker
from ml.eval.retrieval_comparison import compare as compare_retrieval
from ml.eval.traceback_boost import replay


CASES = [
    Case(Instance("demo/project", "demo-1", "a" * 40), (Change("a.py", None),)),
    Case(Instance("demo/project", "demo-2", "b" * 40), ()),
    Case(Instance("demo/project", "demo-3", "c" * 40), (Change("b.py", None),)),
]
TEXTS = {case.instance.instance_id: "sample query" for case in CASES}


@pytest.fixture
def encoder() -> Mock:
    stub = Mock()
    stub.recipe = JINA
    stub.model.device = torch.device("cpu")
    stub.model.dtype = torch.float32
    return stub


@pytest.fixture
def trial() -> Trial:
    return Trial(
        files=1, sections=0, skipped=0, passages=PassageStats(1, 1, 1, 1, 2),
        parse_seconds=1, bm25_seconds=0, vector_seconds=2, search_ms=15,
        query_tokens=10, query_omitted=0, bm25_hits=0, dense_hits=1, shared=0,
        peak_allocated_bytes=None, storage_bytes={"qdrant": 100},
        predictions=(Prediction(UUID(int=1), "a.py", 2, 3, 0.5),),
    )


@pytest.mark.parametrize("method", ["hybrid", "dense"])
def test_reranked_resume_preserves_both_orders(
    db: psycopg.Connection, encoder: Mock, trial: Trial, method: str,
) -> None:
    # Only the first case has a retrievable repair. The third remains a miss.
    distractor = Prediction(UUID(int=2), "other.py", 1, 2, 2 / 61)
    trial = replace(trial, predictions=(distractor, replace(trial.predictions[0], score=2 / 62)))
    matches = [Match(p.chunk_id, p.score, Location(p.path, None, p.start_line, p.end_line),
                     "sample code") for p in trial.predictions]
    model = Mock()
    model.model.device = torch.device("cpu")
    model.model.dtype = torch.float32
    model.rank.return_value = [ScoredPair(2, 1.5, 0, 4), ScoredPair(1, -1.0, 2, 0)]
    base = settings(method, encoder, TEXTS, "a" * 64, fixed=True)
    config = with_reranker(base, model)
    with pytest.raises(ValueError, match="citations"):
        rerank(trial, "sample query", matches[::-1], model)
    model.rank.assert_not_called()
    result = replace(rerank(trial, "sample query", matches, model), elapsed_ms=10)
    evaluate = Mock(return_value=result)
    first = execute(db, CASES, config, evaluate, limit=1)
    run = int(str(first["run_id"]))
    assert sql.status(db) == [(run, f"{method}_reranked", "running", 1, 3)]
    with pytest.raises(ValueError, match="completed reranking"):
        analyze(db, run)
    with pytest.raises(ValueError, match="completed reranking"):
        analyze_confidence(db, run)
    model.model.dtype = torch.bfloat16
    with pytest.raises(ValueError, match="Incompatible"):
        execute(db, CASES, with_reranker(base, model), evaluate, resume=run)

    summary = execute(db, CASES, config, evaluate, resume=run)
    assert execute(db, CASES, config, evaluate, resume=run) == summary
    assert evaluate.call_count == 2
    before, after = summary["before_metrics"], summary["scored_metrics"]
    assert isinstance(before, dict) and isinstance(after, dict)
    assert before["mrr"] == 0.25 and after["mrr"] == 0.5
    assert before["candidate_recall_at_50"] == after["candidate_recall_at_50"] == 0.5
    assert before["p50_ms"] == 15 and after["p50_ms"] == 25
    assert db.execute("""
        SELECT details->'omissions_by_final_rank'->0->>'code'
        FROM retrieval_measurements ORDER BY result_id
    """).fetchall() == [("4",), ("4",)]
    audit = analyze(db, run)
    assert audit["before"] == before and audit["after"] == after
    assert audit["transitions"] == {"kept": 1, "lost": 0, "gained": 0, "missed_both": 1}
    assert audit["excluded"] == {"demo-2": "no_target"}
    counts = audit["issue_counts"]
    assert isinstance(counts, dict) and counts["bge_target_code_trimmed"] == 1
    intervals = audit["intervals_95"]
    assert isinstance(intervals, dict) and intervals["candidate_recall_at_50"] == [0, 0]
    if method == "hybrid":
        thresholds = analyze_confidence(db, run)["thresholds"]
        assert isinstance(thresholds, list)
        assert thresholds[0]["accepted"]["first_hits"] == 0
        assert thresholds[0]["accepted"]["acc_at_5"] == 0.5
        # No frames in these sample queries. Replaying the final BGE order
        # by mistake would give MRR 0.5 instead of the original 0.25.
        with pytest.raises(ValueError, match="issue text"):
            replay(db, run, "a" * 64, {**TEXTS, "demo-1": "edited"})
        boosted = replay(db, run, "a" * 64, TEXTS)
        assert boosted["before"] == before and boosted["changed_orders"] == 0
        assert isinstance(boosted["after"], dict) and boosted["after"]["mrr"] == 0.25
    else:
        with pytest.raises(ValueError, match="hybrid settings"):
            analyze_confidence(db, run)
    # A path still matches the repair labels even if its citation was corrupted.
    db.execute("UPDATE retrieval_predictions SET end_line = end_line + 1 WHERE stage = 'final'")
    with pytest.raises(ValueError, match="citation"):
        analyze(db, run)


def test_file_movements_and_full_coverage_are_distinct() -> None:
    before = ["fix", "fix", "a", "b", "c", "d", "other"]
    after = ["a", "b", "c", "d", "other", "fix", "fix"]
    assert diagnose(["fix"], before, after)["transition"] == "lost"
    assert diagnose(["fix"], after, before)["transition"] == "gained"
    partial = diagnose(["fix", "other", "absent"], before, after)
    assert partial["transition"] == "missed_both"
    assert partial["demoted"] == partial["below_top_five"] == ["fix"]
    assert partial["promoted"] == ["other"]
    assert partial["missing_from_candidates"] == ["absent"]


def test_limit_resume_and_completed_replay(
    db: psycopg.Connection, encoder: Mock, trial: Trial,
) -> None:
    config = settings("dense", encoder, TEXTS, "a" * 64)
    evaluate = Mock(return_value=trial)
    first = execute(db, CASES, config, evaluate, limit=1)
    run = int(str(first["run_id"]))
    assert sql.status(db) == [(run, "dense", "running", 1, 3)]
    assert sql.saved_ids(db, run) == {"demo-1"}
    with pytest.raises(ValueError, match="BM25"):
        report(db, run)
    final = execute(db, CASES, config, evaluate, resume=run)
    assert final["coverage"] == {
        "expected": 3, "saved": 3, "scored": 2, "no_target": 1, "errors": 0, "pending": 0,
    }
    assert final["measurements"] == {
        "index_seconds": 6, "peak_bytes": None, "chunks": 2, "encoded": 2,
        "truncated": 2, "query_tokens_omitted": 0,
    }
    assert execute(db, CASES, config, evaluate, resume=run) == final
    assert [call.args[1] for call in evaluate.call_args_list] == [CASES[0], CASES[2]]


def test_changed_query_cannot_resume(db: psycopg.Connection, encoder: Mock, trial: Trial) -> None:
    config = settings("hybrid", encoder, TEXTS, "a" * 64)
    result = execute(db, CASES, config, Mock(return_value=trial), limit=1)
    changed = settings("hybrid", encoder, {**TEXTS, "demo-3": "new query"}, "a" * 64)
    with pytest.raises(ValueError, match="Incompatible"):
        execute(db, CASES, changed, Mock(), resume=int(str(result["run_id"])))


def test_failed_measurement_rolls_back_both_rankings(
    db: psycopg.Connection, encoder: Mock, trial: Trial,
) -> None:
    config = settings("dense", encoder, TEXTS, "a" * 64)
    broken = replace(trial, peak_allocated_bytes=-1)
    with pytest.raises(psycopg.errors.CheckViolation):
        execute(db, CASES, config, Mock(return_value=broken))
    run, _, state, saved, _ = sql.status(db)[0]
    assert (state, saved) == ("running", 0)
    assert db.execute("SELECT count(*) FROM retrieval_predictions").fetchone() == (0,)
    execute(db, CASES, config, Mock(return_value=trial), resume=run, limit=1)
    assert sql.saved_ids(db, run) == {"demo-1"}


def test_interruption_retries_only_pending_work(
    db: psycopg.Connection, encoder: Mock, trial: Trial,
) -> None:
    config = settings("hybrid", encoder, TEXTS, "a" * 64)
    with pytest.raises(KeyboardInterrupt):
        execute(db, CASES, config, Mock(side_effect=[trial, KeyboardInterrupt()]))
    run = sql.status(db)[0][0]
    assert sql.saved_ids(db, run) == {"demo-1", "demo-2"}
    retry = Mock(return_value=trial)
    execute(db, CASES, config, retry, resume=run)
    retry.assert_called_once_with(run, CASES[2])


def test_chunking_comparison_preserves_ast_resume_and_pairs_only_scored_rows(
    db: psycopg.Connection, encoder: Mock, trial: Trial,
) -> None:
    ast = settings("hybrid", encoder, TEXTS, "a" * 64)
    fixed = settings("hybrid", encoder, TEXTS, "a" * 64, fixed=True)
    evaluator = Mock(return_value=trial)
    left = execute(db, CASES, ast, evaluator, limit=1)
    right = execute(db, CASES, fixed, evaluator)
    a, b = int(str(left["run_id"])), int(str(right["run_id"]))
    partial = compare(db, a, b)
    assert partial["paired_ids"] == ["demo-1"]
    assert partial["fixed_only_scored"] == ["demo-3"]
    assert partial["bootstrap_draws"] == 0
    with pytest.raises(ValueError, match="Incompatible"):
        execute(db, CASES, fixed, evaluator, resume=a)
    execute(db, CASES, settings("hybrid", encoder, TEXTS, "a" * 64), evaluator, resume=a)
    complete = compare(db, a, b)
    assert complete["paired"] == 2 and complete["bootstrap_draws"] == 2000
    assert complete["ast"] == complete["fixed"]
    with pytest.raises(ValueError, match="matching fixed"):
        compare(db, a, a)


def test_paired_bootstrap_uses_fixed_minus_ast_and_shared_positions() -> None:
    first = Evidence(IssueScore(1, 0, 0, None, 10), 1.0, None, 1, 0, 0)
    second = replace(first, score=IssueScore(1, 1, 1, 1, 15))
    intervals = paired_intervals([first], [second], draws=20)
    assert intervals["acc_at_5"] == [1.0, 1.0]
    assert intervals["p50_ms"] == [5.0, 5.0]
    assert "peak_mib" not in intervals
    identical = paired_intervals([first, second], [first, second], draws=20)
    assert all(bounds == [0.0, 0.0] for bounds in identical.values())


def test_embedding_pair_requires_matching_fixed_inputs(
    db: psycopg.Connection, encoder: Mock, trial: Trial,
) -> None:
    config = settings("hybrid", encoder, TEXTS, "a" * 64, fixed=True)
    first = execute(db, CASES, config, Mock(return_value=trial))
    jina = int(str(first["run_id"]))
    encoder.recipe = BGE
    with pytest.raises(ValueError, match="fixed"):
        settings("hybrid", encoder, TEXTS, "a" * 64)
    config = settings("hybrid", encoder, TEXTS, "a" * 64, fixed=True)
    second = execute(db, CASES, config, Mock(return_value=trial), limit=1)
    bge = int(str(second["run_id"]))
    partial = compare_embeddings(db, jina, bge)
    assert partial["paired"] == 1 and partial["bge_minus_jina_95"] == {}
    execute(db, CASES, config, Mock(return_value=trial), resume=bge)
    final = compare_embeddings(db, jina, bge)
    assert final["paired"] == 2 and final["jina"] == final["bge"]
    assert final["bge_minus_jina_95"]["mrr"] == [0.0, 0.0]
    db.execute("""
        UPDATE retrieval_measurements SET chunks = chunks + 1
        WHERE result_id IN (SELECT id FROM evaluation_results WHERE run_id = %s)
    """, (bge,))
    with pytest.raises(ValueError, match="coverage"):
        compare_embeddings(db, jina, bge)


def test_retrieval_comparison_uses_one_intersection_and_matched_models(
    db: psycopg.Connection, encoder: Mock, trial: Trial,
) -> None:
    digest = "a" * 64
    keyword = keyword_settings(TEXTS, digest)
    dense = settings("dense", encoder, TEXTS, digest, fixed=True)
    hybrid = settings("hybrid", encoder, TEXTS, digest, fixed=True)
    evaluate = Mock(return_value=trial)
    first = execute(db, CASES, keyword, evaluate, limit=1)
    second = execute(db, CASES, dense, evaluate)
    third = execute(db, CASES, hybrid, evaluate)
    a, b, c = [int(str(summary["run_id"])) for summary in (first, second, third)]
    partial = compare_retrieval(db, a, b, c)
    assert partial["paired_ids"] == ["demo-1"] and partial["intervals_95"] == {}
    execute(db, CASES, keyword, evaluate, resume=a)
    final = compare_retrieval(db, a, b, c)
    assert final["paired"] == 2 and final["bootstrap_draws"] == 2000
    assert final["intervals_95"]["hybrid_minus_bm25"]["acc_at_5"] == [0, 0]
    assert final["metrics"]["dense"] == final["metrics"]["hybrid"]
    with pytest.raises(ValueError, match="order"):
        compare_retrieval(db, a, c, b)
    encoder.recipe = BGE
    other = execute(db, CASES, settings("dense", encoder, TEXTS, digest, fixed=True), evaluate)
    with pytest.raises(ValueError, match="encoder"):
        compare_retrieval(db, a, int(str(other["run_id"])), c)
