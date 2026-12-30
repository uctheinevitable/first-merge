"""Read resumable validation checkpoints and store per-issue performance evidence."""

import psycopg
from psycopg.types.json import Jsonb


def checkpoint(conn: psycopg.Connection, run: int) -> tuple[dict[str, object], str]:
    """Keep the original AST BM25 baseline and pilot runs in their own runners."""
    cursor = conn.execute("""
        SELECT method, dataset, dataset_revision, split_name, manifest_sha256,
               seed, expected_count, settings, hardware, status
        FROM evaluation_runs
        WHERE id = %s AND split_name = 'validation'
          AND method IN ('dense', 'hybrid', 'bm25_fixed', 'dense_reranked', 'hybrid_reranked')
    """, (run,))
    row = cursor.fetchone()
    if row is None or cursor.description is None:
        raise ValueError("Unknown retrieval experiment")
    return dict(zip([c.name for c in cursor.description][:-1], row[:-1], strict=True)), row[-1]


def saved_ids(conn: psycopg.Connection, run: int) -> set[str]:
    """A scored result without its measurement cannot be silently skipped."""
    rows = conn.execute("""
        SELECT r.instance_id, r.outcome, m.result_id
        FROM evaluation_results r LEFT JOIN retrieval_measurements m ON m.result_id = r.id
        WHERE r.run_id = %s
    """, (run,)).fetchall()
    if any((outcome == "scored") != (measurement is not None) for _, outcome, measurement in rows):
        raise ValueError("Inconsistent measurement checkpoint")
    return {key for key, _, _ in rows}


def save_measurement(
    conn: psycopg.Connection, result_id: int, *, index_seconds: float,
    peak_allocated_bytes: int | None, chunks: int, encoded: int, truncated: int,
    query_omitted: int, details: dict[str, object],
) -> None:
    """Call inside the same transaction as save_result and both prediction lists."""
    conn.execute("""
        INSERT INTO retrieval_measurements (
            result_id, index_seconds, peak_allocated_bytes, chunks, encoded,
            truncated, query_omitted, details
        ) VALUES (%s, %s, %s, %s, %s, %s, %s, %s)
    """, (result_id, index_seconds, peak_allocated_bytes, chunks, encoded,
          truncated, query_omitted, Jsonb(details)))


def totals(conn: psycopg.Connection, run: int) -> dict[str, int | float | None]:
    """Preserve null for unavailable VRAM and runs with no scored measurements."""
    cursor = conn.execute("""
        SELECT sum(m.index_seconds) AS index_seconds, max(m.peak_allocated_bytes) AS peak_bytes,
               sum(m.chunks) AS chunks, sum(m.encoded) AS encoded,
               sum(m.truncated) AS truncated, sum(m.query_omitted) AS query_tokens_omitted
        FROM retrieval_measurements m JOIN evaluation_results r ON r.id = m.result_id
        WHERE r.run_id = %s
    """, (run,))
    row = cursor.fetchone()
    assert cursor.description is not None and row is not None
    return dict(zip((c.name for c in cursor.description), row, strict=True))


def status(conn: psycopg.Connection) -> list[tuple[int, str, str, int, int]]:
    """List progress without reading model weights or benchmark data."""
    return conn.execute("""
        SELECT v.id, v.method, v.status, count(r.id), v.expected_count
        FROM evaluation_runs v LEFT JOIN evaluation_results r ON r.run_id = v.id
        WHERE v.method IN ('dense', 'hybrid', 'bm25_fixed', 'dense_reranked', 'hybrid_reranked')
          AND v.split_name = 'validation'
        GROUP BY v.id ORDER BY v.id DESC
    """).fetchall()
