"""Validate a completed BM25 run against the frozen labels and both ranking stages."""

from collections import defaultdict
from math import isfinite

import psycopg
from psycopg.rows import dict_row

from database.queries.evaluation import Prediction
from ml.data.history import Case
from ml.eval.baseline import Configuration
from ml.eval.harness import DEPTH
from ml.eval.metrics import score_issue


def _rankings(conn: psycopg.Connection, run: int) -> dict[tuple[int, str], list[Prediction]]:
    """Check positions before collapsing paths. Repeated files still consume chunk slots."""
    stages: dict[tuple[int, str], list[Prediction]] = defaultdict(list)
    for result, stage, position, key, path, start, end, score in conn.execute("""
        SELECT p.result_id, p.stage, p.position, p.chunk_id, p.path,
               p.start_line, p.end_line, p.score
        FROM retrieval_predictions p JOIN evaluation_results e ON e.id = p.result_id
        WHERE e.run_id = %s ORDER BY p.result_id, p.stage, p.position
    """, (run,)):
        ranking = stages[result, stage]
        if position != len(ranking) + 1 or position > DEPTH or not isfinite(score) or score <= 0:
            raise ValueError(f"Invalid {stage} position or score for result {result}")
        if ranking and (-score, key) < (-ranking[-1].score, ranking[-1].chunk_id):
            raise ValueError(f"Incorrect {stage} ranking order for result {result}")
        ranking.append(Prediction(key, path, start, end, score))
    return stages


def check_run(
    conn: psycopg.Connection, run: int, cases: list[Case], config: Configuration,
) -> dict[str, tuple[Prediction, ...]]:
    """Return verified rankings keyed by instance ID, including genuine zero-hit searches."""
    with conn.cursor(row_factory=dict_row) as cursor:
        cursor.execute("SELECT * FROM evaluation_runs WHERE id = %s", (run,))
        metadata = cursor.fetchone()
        if not metadata or metadata["status"] != "completed":
            raise ValueError("Select an existing completed run")
        for field, expected in config.items():
            if metadata[field] != expected:
                raise ValueError(f"Run {run} differs from the current baseline in {field}")

    rows = conn.execute("""
        SELECT instance_id, id, repository, base_commit, outcome, target_paths,
               hits_at_5, candidate_hits_at_50, first_rank, latency_ms
        FROM evaluation_results WHERE run_id = %s
    """, (run,)).fetchall()
    saved = {row[0]: row[1:] for row in rows}
    if len(rows) != len(cases) or set(saved) != {case.instance.instance_id for case in cases}:
        raise ValueError("Saved instances differ from the frozen validation sample")

    stages = _rankings(conn, run)
    verified = {}
    for case in cases:
        row = case.instance
        key = row.instance_id
        result, repo, sha, outcome, paths, hits, candidates, rank, ms = saved[key]
        targets = sorted({change.path for change in case.targets})
        if (repo, sha, paths) != (row.repo, row.base_commit.lower(), targets):
            raise ValueError(f"Repository, commit or targets differ for {key}")
        if case.error or outcome != ("scored" if targets else "no_target"):
            raise ValueError(f"Unresolved error or incorrect outcome for {key}")
        final = stages.get((result, "final"), [])
        if final != stages.get((result, "candidate"), []):
            raise ValueError(f"Candidate and final BM25 rankings differ for {key}")
        if not targets:
            if final or any(value is not None for value in (hits, candidates, rank, ms)):
                raise ValueError(f"Excluded issue has measurements: {key}")
            continue
        files = [item.path for item in final]
        score = score_issue(targets, files, candidate_chunks=files, latency_ms=ms)
        if score is None or (score.hits_at_5, score.candidate_hits_at_50, score.first_rank) != (
            hits, candidates, rank
        ):
            raise ValueError(f"Stored metrics disagree with ranked files for {key}")
        verified[key] = tuple(final)
    return verified
