"""Rank live issue evidence while keeping documentation outside the code budget."""

from collections.abc import Callable
from dataclasses import dataclass
from functools import lru_cache
import logging
from pathlib import Path
from typing import TYPE_CHECKING
from uuid import UUID

import psycopg

from backend.brief.reproduction import related_tests, runner_line, runner_section
from backend.index.bm25 import build_collections
from backend.index.fixed_chunks import VERSION
from backend.index.tokenizer import tokenize
from backend.retrieve.bm25 import Match, rank
from backend.retrieve.fusion import DEPTH, reciprocal_rank_fusion
from database.queries import indexing, retrieval
from database.queries.bm25 import collections

if TYPE_CHECKING:
    from backend.index.embedding_cache import BatchResult
    from backend.index.embeddings import JinaEncoder


type Progress = Callable[[str], None]


@dataclass(frozen=True)
class Search:
    """Preserve all candidate chunks until the brief chooses distinct files."""

    issue: retrieval.Issue
    candidates: list[Match]
    docs: list[Match]
    reasons: dict[UUID, str]
    method: str
    notice: str
    omitted: int
    tests: list[tuple[Match, str]]
    runner: Match | None


@lru_cache(maxsize=1)
def _encoder() -> JinaEncoder:
    # The single-worker analysis queue serializes use of this resident model.
    # Keep vector imports lazy so the keyword path can run without CUDA or weights.
    from backend.index.embeddings import JinaEncoder

    return JinaEncoder.load(offline=True)


def _semantic(
    rows: list[tuple[UUID, str]], text: str, progress: Progress,
) -> tuple[list[UUID], int]:
    from backend.index.vector_store import open_code_index

    progress("Loading the local Jina code model")
    encoder = _encoder()
    query = encoder.encode(text, "query")
    done = 0

    def advance(group: BatchResult) -> None:
        nonlocal done
        done += len(group.items)
        progress(f"Indexing code vectors · {done:,} of {len(rows):,} chunks")

    progress("Opening the local code index")
    with open_code_index(encoder, rows, on_batch=advance) as index:
        progress("Searching code by meaning")
        ranked = index.rank(query, DEPTH)
    return [key for key, _ in ranked], query.total_tokens - query.used_tokens


def search(
    conn: psycopg.Connection, snapshot_id: int, number: int, *, root: Path, progress: Progress,
) -> Search:
    """Read once, rank outside the transaction, then verify the issue and file versions."""
    with conn.transaction():
        issue = retrieval.load_issue(conn, snapshot_id, number)
        before = indexing.existing_files(conn, snapshot_id)
        rows = collections(conn, snapshot_id)
    terms = tokenize(issue.text)
    progress("Matching issue keywords in code and documentation")
    indexes = build_collections(rows, root=root)
    code = rank(indexes["code"], terms, DEPTH)
    docs = rank(indexes["docs"], terms, 5)
    versions = {version for path, (_, version) in before.items() if path.endswith(".py")}
    method, notice, omitted = "BM25", "", 0
    reasons: dict[UUID, str] = {}
    if versions and versions != {VERSION}:
        notice = ("This snapshot uses older code boundaries. For hybrid search, run "
                  f"python -m backend.index.pipeline --cached-id {snapshot_id} and retry.")
    elif rows["code"]:
        try:
            semantic, omitted = _semantic(rows["code"], issue.text, progress)
        except (ImportError, OSError, RuntimeError, ValueError) as error:
            # Only a failed vector stage may fall back. Never conceal a stale
            # citation, database error or failure to read the keyword index.
            logging.warning("Vector search unavailable (%s)", type(error).__name__)
            notice = "Semantic search is unavailable. Showing keyword matches from this commit."
        else:
            progress("Combining keyword and semantic rankings")
            fused = reciprocal_rank_fusion([key for key, _ in code], semantic)
            code = [(hit.chunk_id, hit.score) for hit in fused]
            method = "Hybrid"
            for hit in fused:
                signals = []
                if hit.bm25_rank is not None:
                    signals.append(f"Keyword rank {hit.bm25_rank}")
                if hit.dense_rank is not None:
                    signals.append(f"Semantic rank {hit.dense_rank}")
                reasons[hit.chunk_id] = " · ".join(signals)

    progress("Finding related tests and documented test instructions")
    tests = related_tests(rows["code"], code, issue)
    section = runner_section(rows["docs"])
    progress("Checking citations and preparing previews")
    keys = [key for key, _ in code + docs] + list(tests)
    if section is not None:
        keys.append(section)
    with conn.transaction():
        sources = retrieval.sources(conn, snapshot_id, keys) if keys else {}
        if (retrieval.load_issue(conn, snapshot_id, number) != issue
                or indexing.existing_files(conn, snapshot_id) != before
                or any(key not in sources for key in keys)):
            raise ValueError("Issue or indexed snapshot changed during analysis. Retry the search.")
    # Reuse the original match for overlapping results. Supplemental matches
    # carry no retrieval score and never enter the confidence calculation.
    matches = {key: Match(key, score, *sources[key]) for key, score in code}
    related = [(matches[key] if key in matches else Match(key, 0.0, *sources[key]), reason)
               for key, reason in tests.items()]
    runner = runner_line(Match(section, 0.0, *sources[section])) if section is not None else None
    return Search(issue, list(matches.values()),
                  [Match(key, score, *sources[key]) for key, score in docs],
                  reasons, method, notice, omitted, related, runner)
