"""Isolate a pre-fix snapshot and evaluate BM25 without exposing benchmark labels."""

from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter
import warnings

import duckdb
import psycopg

from backend.index.bm25 import SearchIndex, build_indexes
from backend.index.fixed_chunks import FixedChunks
from backend.index.pipeline import IndexResult, index_snapshot
from backend.index.tokenizer import tokenize
from backend.ingest.snapshot import Snapshot
from backend.retrieve.bm25 import rank
from database.migrate import migrate
from database.queries import benchmark, retrieval
from database.queries.evaluation import Prediction
from ml.data.split import Instance


DEPTH = 50


@dataclass(frozen=True)
class Measurement:
    """The temporary index is discarded. Only the ranked evidence leaves the sandbox."""

    predictions: tuple[Prediction, ...]
    latency_ms: float
    indexing_seconds: float
    files: int
    chunks: int
    sections: int
    skipped: tuple[str, ...]
    postgres_bytes: int
    cache_bytes: int


def issue_text(path: Path, instance: Instance) -> str:
    """Require the exact historical row. Never include hints or patch contents."""
    with duckdb.connect(":memory:") as db:
        rows = db.execute("""
            SELECT problem_statement FROM read_parquet(?)
            WHERE repo = ? AND instance_id = ? AND base_commit = ?
        """, [str(path), instance.repo, instance.instance_id, instance.base_commit]).fetchall()
    if len(rows) != 1 or not (rows[0][0] or "").strip():
        raise ValueError("Expected one non-empty historical problem statement")
    return rows[0][0]


def _search(
    conn: psycopg.Connection, snapshot_id: int, index: SearchIndex, text: str,
) -> tuple[Prediction, ...]:
    hits = rank(index, tokenize(text), limit=DEPTH)
    locations = retrieval.sources(conn, snapshot_id, [key for key, _ in hits]) if hits else {}
    result = []
    for key, score in hits:
        if key not in locations:
            raise ValueError("Ranked chunk is missing from the historical snapshot")
        loc, _ = locations[key]
        result.append(Prediction(key, loc.path, loc.start_line, loc.end_line, score))
    return tuple(result)


@contextmanager
def scratch_snapshot(
    conn: psycopg.Connection, instance: Instance, snapshot: Snapshot, *, root: Path,
    fixed: FixedChunks | None = None,
) -> Iterator[tuple[Path, IndexResult, float]]:
    """Yield temporary storage, parsed rows and start time. Roll back even on failure."""
    if conn.info.dbname != "firstmerge_test":
        raise ValueError("Historical indexing requires firstmerge_test")
    if snapshot.commit_sha != instance.base_commit.lower():
        raise ValueError("Snapshot does not match the frozen base commit")
    root.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=root) as folder, conn.transaction(force_rollback=True):
        cache = Path(folder)
        # A separate search path prevents historical commits from becoming live briefs.
        conn.execute("CREATE SCHEMA evaluation_pilot")
        conn.execute("SET LOCAL search_path TO evaluation_pilot")
        migrate(conn)
        start = perf_counter()
        # Older regex literals can warn on every commit. Keep real parse failures
        # and unrelated warnings visible, and restore the filters before ranking.
        with warnings.catch_warnings():
            warnings.filterwarnings("ignore", message=".*invalid escape sequence", category=SyntaxWarning)
            stored = index_snapshot(conn, instance.repo, snapshot, cache_root=cache / "chunks", fixed=fixed)
        yield cache, stored, start


def measure(
    conn: psycopg.Connection, instance: Instance, snapshot: Snapshot, text: str, *, root: Path,
) -> Measurement:
    """Build fresh indexes in a rollback-only schema, then time one code search."""
    with scratch_snapshot(conn, instance, snapshot, root=root) as (cache, stored, start):
        indexes = build_indexes(conn, stored.snapshot_id, root=cache / "bm25")
        indexing = perf_counter() - start
        if benchmark.counts(conn, stored.snapshot_id) != (stored.files, stored.chunks, stored.sections):
            raise ValueError("Index counts do not match the stored snapshot")
        if indexes["code"].model is None:
            raise ValueError("No searchable code in the historical snapshot")

        start = perf_counter()
        predictions = _search(conn, stored.snapshot_id, indexes["code"], text)
        latency = (perf_counter() - start) * 1000
        size = sum(p.stat().st_size for p in cache.rglob("*") if p.is_file())
        return Measurement(
            predictions, latency, indexing, stored.files, stored.chunks, stored.sections,
            stored.skipped, benchmark.storage_bytes(conn), size,
        )
