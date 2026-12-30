"""Measure retrieval on one historical snapshot without repair labels."""

from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from time import perf_counter
from typing import Literal
from uuid import UUID

import psycopg
import torch

from backend.index.bm25 import build_code_index
from backend.index.embedding_cache import BatchResult
from backend.index.embeddings import LocalEncoder
from backend.index.fixed_chunks import FixedChunks
from backend.index.tokenizer import tokenize
from backend.index.vector_store import open_code_index
from backend.ingest.snapshot import Snapshot
from backend.retrieve.bm25 import Match, rank
from backend.retrieve.fusion import DEPTH, reciprocal_rank_fusion
from database.queries import benchmark, retrieval
from database.queries.bm25 import collections
from database.queries.evaluation import Prediction
from ml.data.split import Instance
from ml.eval.harness import scratch_snapshot


Method = Literal["dense", "hybrid"]


@dataclass
class PassageStats:
    """Token counts cover every indexed row, including repeated passages."""

    chunks: int = 0
    encoded: int = 0
    batches: int = 0
    truncated: int = 0
    omitted_tokens: int = 0

    def record(self, group: BatchResult) -> None:
        self.chunks += len(group.items)
        self.encoded += group.misses
        self.batches += group.batches
        for item in group.items:
            self.truncated += int(item.total_tokens > item.used_tokens)
            self.omitted_tokens += item.total_tokens - item.used_tokens


@dataclass(frozen=True)
class Trial:
    """Only measurements and ranked citations survive the scratch rollback."""

    files: int
    sections: int
    skipped: int
    passages: PassageStats
    parse_seconds: float
    bm25_seconds: float
    vector_seconds: float
    search_ms: float
    query_tokens: int
    query_omitted: int
    bm25_hits: int
    dense_hits: int
    shared: int
    peak_allocated_bytes: int | None
    storage_bytes: dict[str, int]
    predictions: tuple[Prediction, ...]

    @property
    def index_seconds(self) -> float:
        return self.parse_seconds + self.bm25_seconds + self.vector_seconds


def _citations(
    conn: psycopg.Connection, sid: int, ranked: list[tuple[UUID, float]],
    capture: list[Match] | None = None,
) -> tuple[Prediction, ...]:
    """Optionally retain shortlisted sources from the same timed citation lookup."""
    sources = retrieval.sources(conn, sid, [key for key, _ in ranked])
    predictions = []
    for key, score in ranked:
        if key not in sources:
            raise ValueError("Missing historical citation")
        loc, content = sources[key]
        if capture is not None:
            capture.append(Match(key, score, loc, content))
        predictions.append(Prediction(key, loc.path, loc.start_line, loc.end_line, score))
    return tuple(predictions)


def measure_keywords(
    conn: psycopg.Connection, instance: Instance, snapshot: Snapshot, text: str, *,
    root: Path, fixed: FixedChunks,
) -> Trial:
    """Time the same fixed code rows on CPU without a vector index or model weights."""
    with scratch_snapshot(conn, instance, snapshot, root=root, fixed=fixed) as (cache, stored, start):
        sid = stored.snapshot_id
        rows = collections(conn, sid)["code"]
        parsed = perf_counter()
        if not rows or benchmark.counts(conn, sid) != (stored.files, stored.chunks, stored.sections):
            raise ValueError("Empty or inconsistent historical code index")
        before_bm25 = perf_counter()
        lexical = build_code_index(rows, root=cache / "bm25")
        before_search = perf_counter()
        terms = tokenize(text)
        hits = rank(lexical, terms, DEPTH)
        predictions = _citations(conn, sid, hits)
        elapsed = (perf_counter() - before_search) * 1000
        sizes = {
            name: sum(p.stat().st_size for p in (cache / name).rglob("*") if p.is_file())
            for name in ("chunks", "bm25")
        }
        sizes["postgres"] = benchmark.storage_bytes(conn)
        return Trial(
            files=stored.files, sections=stored.sections, skipped=len(stored.skipped),
            passages=PassageStats(chunks=stored.chunks), parse_seconds=parsed - start,
            bm25_seconds=before_search - before_bm25, vector_seconds=0, search_ms=elapsed,
            query_tokens=len(terms), query_omitted=0, bm25_hits=len(hits), dense_hits=0, shared=0,
            peak_allocated_bytes=None, storage_bytes=sizes, predictions=predictions,
        )


def measure_retrieval(
    conn: psycopg.Connection, instance: Instance, snapshot: Snapshot, text: str,
    encoder: LocalEncoder, *, root: Path, batch_size: int,
    progress: Callable[[int, int], None] | None = None,
    method: Method = "hybrid", embedding_root: Path | None = None,
    fixed: FixedChunks | None = None,
    capture: list[Match] | None = None,
) -> Trial:
    """Rebuild Qdrant and optionally fill an empty shortlist for offline reranking.

    Keep source text outside Trial so existing reports never serialize code.
    """
    if capture:
        raise ValueError("Use an empty candidate list for each issue")
    if method not in ("dense", "hybrid"):
        raise ValueError("Expected dense or hybrid retrieval")
    if batch_size < 1:
        raise ValueError("Batch size must be positive")
    device = encoder.model.device
    if device.type == "cuda":
        torch.cuda.synchronize(device)
        torch.cuda.reset_peak_memory_stats(device)
    stats = PassageStats()
    with scratch_snapshot(conn, instance, snapshot, root=root, fixed=fixed) as (cache, stored, start):
        sid = stored.snapshot_id
        rows = collections(conn, sid)["code"]
        parsed = perf_counter()
        if not rows or benchmark.counts(conn, sid) != (stored.files, stored.chunks, stored.sections):
            raise ValueError("Empty or inconsistent historical code index")

        def observe(group: BatchResult) -> None:
            stats.record(group)
            if progress is not None:
                progress(stats.chunks, len(rows))

        before_bm25 = perf_counter()
        lexical = build_code_index(rows, root=cache / "bm25") if method == "hybrid" else None
        before_vectors = perf_counter()
        with open_code_index(
            encoder, rows, root=cache / "qdrant", cache_root=embedding_root or cache / "embeddings",
            batch_size=batch_size, on_batch=observe,
        ) as index:
            if index.reused or stats.chunks != stored.chunks:
                raise ValueError("Expected a complete cold vector build")
            # Inference copies vectors to CPU. Synchronize explicitly at timing
            # boundaries so outstanding CUDA work cannot shift into the next phase.
            if device.type == "cuda":
                torch.cuda.synchronize(device)
            before_search = perf_counter()
            left = [] if lexical is None else [key for key, _ in rank(lexical, tokenize(text), DEPTH)]
            query = encoder.encode(text, "query")
            ranked = index.rank(query, DEPTH)
            right = [key for key, _ in ranked]
            # Dense-only trials retain cosine scores, including negative values.
            if lexical is not None:
                ranked = [(hit.chunk_id, hit.score) for hit in reciprocal_rank_fusion(left, right)]
            predictions = _citations(conn, sid, ranked, capture)
            if device.type == "cuda":
                torch.cuda.synchronize(device)
            search_ms = (perf_counter() - before_search) * 1000

        # Close Qdrant before measuring its on-disk files. Database sizes include
        # table indexes but exclude WAL and unrelated PostgreSQL storage.
        sizes = {
            name: sum(p.stat().st_size for p in (cache / name).rglob("*") if p.is_file())
            for name in ("chunks", "bm25", "embeddings", "qdrant")
        }
        sizes["postgres"] = benchmark.storage_bytes(conn)
        peak = torch.cuda.max_memory_allocated(device) if device.type == "cuda" else None
        return Trial(
            files=stored.files, sections=stored.sections, skipped=len(stored.skipped),
            passages=stats, parse_seconds=parsed - start,
            bm25_seconds=before_vectors - before_bm25 if lexical is not None else 0.0,
            vector_seconds=before_search - before_vectors, search_ms=search_ms,
            query_tokens=query.total_tokens, query_omitted=query.total_tokens - query.used_tokens,
            bm25_hits=len(left), dense_hits=len(right), shared=len(set(left).intersection(right)),
            peak_allocated_bytes=peak, storage_bytes=sizes, predictions=tuple(predictions),
        )


# Keep the original pilot entry point for the existing CLI and notebooks.
measure_hybrid = measure_retrieval
