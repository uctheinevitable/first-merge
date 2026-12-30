"""Explain how keyword and semantic rankings combine for a live issue."""

import argparse
from dataclasses import dataclass
from pathlib import Path

import psycopg

from backend.index.bm25 import ROOT as BM25_ROOT, build_code_index
from backend.index.embedding_cache import ROOT as CACHE_ROOT
from backend.index.embeddings import JinaEncoder
from backend.index.tokenizer import tokenize
from backend.index.vector_store import ROOT as VECTOR_ROOT
from backend.retrieve import bm25, dense
from backend.retrieve.fusion import DEPTH, RRF_K, FusedHit, reciprocal_rank_fusion
from database.connection import connect
from database.queries import retrieval as sql
from database.queries.bm25 import collections


@dataclass(frozen=True)
class HybridResult:
    """Keep the full candidate list even when displaying only a few citations."""

    issue: sql.Issue
    bm25_count: int
    dense_count: int
    overlap: int
    omitted_tokens: int
    ranking: list[FusedHit]
    matches: list[bm25.Match]


def retrieve_issue(
    encoder: JinaEncoder, snapshot_id: int, number: int, *,
    bm25_root: Path = BM25_ROOT, vector_root: Path = VECTOR_ROOT, cache_root: Path = CACHE_ROOT,
) -> HybridResult:
    """Rank the same code rows twice, then resolve only the fused candidates."""
    with connect() as conn:
        issue = sql.load_issue(conn, snapshot_id, number)
        rows = collections(conn, snapshot_id)["code"]

    index = build_code_index(rows, root=bm25_root)
    lexical = bm25.rank(index, tokenize(issue.text), DEPTH)
    semantic, _, omitted = dense.rank_code(
        encoder, rows, issue.text, limit=DEPTH, root=vector_root, cache_root=cache_root,
    )
    left = [key for key, _ in lexical]
    right = [key for key, _ in semantic]
    ranking = reciprocal_rank_fusion(left, right)
    matches = dense.citations(snapshot_id, issue, [(hit.chunk_id, hit.score) for hit in ranking])
    return HybridResult(
        issue, len(left), len(right), len(set(left).intersection(right)), omitted, ranking, matches,
    )


def show(result: HybridResult, limit: int = 5) -> None:
    """Display chunk ranks, including gaps for candidates found by only one method."""
    issue = result.issue
    print(f"{ascii(issue.repository)} #{issue.number} at {issue.commit_sha} | {ascii(issue.title)}")
    print(f"BM25 {result.bm25_count} | dense {result.dense_count} | shared {result.overlap} | "
          f"fused {len(result.matches)} | k={RRF_K}")
    print(f"Dense query tokens omitted: {result.omitted_tokens}")
    print("Rank  BM25  Dense  RRF       Code citation")
    for i, (hit, match) in enumerate(zip(result.ranking, result.matches, strict=True), 1):
        if i > limit:
            break
        loc = match.location
        print(f"{i:4}  {hit.bm25_rank or '-':>4}  {hit.dense_rank or '-':>5}  "
              f"{hit.score:.6f}  {ascii(loc.path)} L{loc.start_line}-L{loc.end_line} "
              f"{ascii(loc.label or '')}")
    if not result.matches:
        print("No indexed code chunks.")


def main() -> None:
    """Use the dense demo selection unless both snapshot and issue are supplied."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("snapshot_id", type=int, nargs="?")
    parser.add_argument("issue_number", type=int, nargs="?")
    parser.add_argument("--limit", type=int, default=5, help="Number of fused chunks to display")
    args = parser.parse_args()
    snapshot, number = args.snapshot_id, args.issue_number
    if (snapshot is None) != (number is None) or not 1 <= args.limit <= DEPTH:
        parser.error(f"Supply both IDs or neither, and a limit between 1 and {DEPTH}.")
    try:
        if snapshot is None:
            with connect() as conn:
                snapshot, number = sql.smallest_search(conn)
        print(f"Snapshot {snapshot}, issue #{number}", flush=True)
        show(retrieve_issue(JinaEncoder.load(offline=True), snapshot, number), args.limit)
    except psycopg.Error as error:
        parser.exit(1, f"Database read failed ({error.sqlstate or type(error).__name__}).\n")
    except (OSError, ValueError, RuntimeError) as error:
        parser.exit(1, f"{error}\n")


if __name__ == "__main__":
    main()
