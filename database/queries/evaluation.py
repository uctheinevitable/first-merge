"""Persist benchmark evidence without depending on live repository or issue rows."""

from dataclasses import dataclass
from uuid import UUID

import psycopg
from psycopg.types.json import Jsonb

from ml.data.split import Instance
from ml.eval.metrics import score_issue


@dataclass(frozen=True)
class Prediction:
    """A ranked chunk keeps its original citation even after snapshot cleanup."""

    chunk_id: UUID
    path: str
    start_line: int
    end_line: int
    score: float


def start_run(
    conn: psycopg.Connection, *, method: str, dataset: str, dataset_revision: str,
    split_name: str, manifest_sha256: str, seed: int, expected_count: int,
    settings: dict[str, object], hardware: dict[str, object],
) -> int:
    """Start a distinct trial even when its configuration repeats a previous run."""
    row = conn.execute("""
        INSERT INTO evaluation_runs (
            method, dataset, dataset_revision, split_name, manifest_sha256,
            seed, expected_count, settings, hardware
        ) VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s) RETURNING id
    """, (method, dataset, dataset_revision, split_name, manifest_sha256,
          seed, expected_count, Jsonb(settings), Jsonb(hardware))).fetchone()
    assert row is not None
    return row[0]


def _remaining(conn: psycopg.Connection, run_id: int) -> int:
    """Serialize the last result with finalization so a closed run cannot grow."""
    run = conn.execute("""
        SELECT expected_count FROM evaluation_runs
        WHERE id = %s AND status = 'running' FOR UPDATE
    """, (run_id,)).fetchone()
    if run is None:
        raise ValueError("Run is missing or already closed")
    count = conn.execute(
        "SELECT count(*) FROM evaluation_results WHERE run_id = %s", (run_id,)
    ).fetchone()
    assert count is not None
    return run[0] - count[0]


def save_result(
    conn: psycopg.Connection, run_id: int, instance: Instance, *,
    targets: tuple[str, ...], candidates: tuple[Prediction, ...] = (),
    final: tuple[Prediction, ...] = (), latency_ms: float | None = None,
    error: str | None = None,
) -> int:
    """Compute counts from the same ranked evidence saved in this transaction.

    Use an explicit error for failed processing. Empty targets alone indicate
    an exclusion, while empty rankings with a measured latency are a miss.
    """
    paths = sorted(set(targets))
    metrics = None
    if error is not None or not paths:
        if candidates or final or latency_ms is not None:
            raise ValueError("Unscored results cannot carry predictions or timing")
        outcome = "error" if error is not None else "no_target"
        reason = error if error is not None else "No eligible target"
    else:
        if latency_ms is None:
            raise ValueError("A scored issue requires measured latency")
        outcome, reason = "scored", None
        metrics = score_issue(
            paths, (item.path for item in final),
            candidate_chunks=(item.path for item in candidates), latency_ms=latency_ms,
        )

    with conn.transaction():
        if _remaining(conn, run_id) <= 0:
            raise ValueError("Run already contains the expected number of issues")
        row = conn.execute("""
            INSERT INTO evaluation_results (
                run_id, instance_id, repository, base_commit, outcome, reason, target_paths,
                hits_at_5, candidate_hits_at_50, first_rank, latency_ms
            ) VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s) RETURNING id
        """, (run_id, instance.instance_id, instance.repo, instance.base_commit.lower(),
              outcome, reason, paths, metrics.hits_at_5 if metrics else None,
              metrics.candidate_hits_at_50 if metrics else None,
              metrics.first_rank if metrics else None, latency_ms)).fetchone()
        assert row is not None
        with conn.cursor() as cursor:
            for stage, ranking in (("candidate", candidates), ("final", final)):
                if ranking:
                    cursor.executemany("""
                        INSERT INTO retrieval_predictions (
                            result_id, stage, position, chunk_id, path, start_line, end_line, score
                        ) VALUES (%s, %s, %s, %s, %s, %s, %s, %s)
                    """, [
                        (row[0], stage, pos, item.chunk_id, item.path,
                         item.start_line, item.end_line, item.score)
                        for pos, item in enumerate(ranking, 1)
                    ])
        return row[0]


def finish_run(conn: psycopg.Connection, run_id: int, *, failed: bool = False) -> None:
    """A completed run accounts for every issue, including exclusions and errors."""
    with conn.transaction():
        if _remaining(conn, run_id) != 0 and not failed:
            raise ValueError("Cannot complete a run with missing results")
        conn.execute("""
            UPDATE evaluation_runs SET status = %s, finished_at = clock_timestamp()
            WHERE id = %s
        """, ("failed" if failed else "completed", run_id))
