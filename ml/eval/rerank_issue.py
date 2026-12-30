"""Inspect how offline BGE changes hybrid chunk ranks for one cached open issue."""

import argparse
from dataclasses import dataclass
from time import perf_counter

import psycopg

from backend.brief.search import Search, search
from backend.index.bm25 import ROOT
from backend.retrieve.bm25 import Match
from backend.retrieve.fusion import DEPTH
from backend.retrieve.reranker import Reranker, ScoredPair
from database.connection import connect
from database.queries.retrieval import smallest_search


@dataclass(frozen=True)
class Movement:
    """Keep the original source attached even when several windows share a file."""

    rank: int
    pair: ScoredPair
    match: Match


def _candidates(result: Search) -> list[Match]:
    # Reject a keyword fallback before loading the second model.
    if result.method != "Hybrid":
        raise ValueError(result.notice or "Hybrid code candidates required.")
    if not result.candidates:
        raise ValueError("No code candidates to rerank.")
    return result.candidates[:DEPTH]


def compare(issue: str, candidates: list[Match], model: Reranker) -> list[Movement]:
    """Rescore a prepared shortlist without changing the brief's order."""
    # Match the path and source format used for retrieval. Never include docs.
    passages = [f"{item.location.path}\n{item.content}" for item in candidates]
    pairs = model.rank(issue, passages)
    if sorted(pair.input_rank for pair in pairs) != list(range(1, len(candidates) + 1)):
        raise ValueError("Expected each hybrid candidate exactly once.")
    return [
        Movement(rank, pair, candidates[pair.input_rank - 1])
        for rank, pair in enumerate(pairs, 1)
    ]


def inspect_issue(snapshot: int | None = None, number: int | None = None) -> list[Movement]:
    """Print all rank changes and return rows in BGE order for notebook analysis."""
    with connect() as conn:
        if snapshot is None and number is None:
            snapshot, number = smallest_search(conn)
            conn.commit()  # End the selection read before potentially long vector work.
        if snapshot is None or number is None:
            raise ValueError("Supply both snapshot ID and issue number or neither.")
        result = search(conn, snapshot, number, root=ROOT, progress=print)

    issue = result.issue
    print(f"Snapshot {snapshot} | {ascii(issue.repository)} #{number} at {issue.commit_sha}")
    print(ascii(issue.title))
    candidates = _candidates(result)
    model = Reranker.load(offline=True)
    start = perf_counter()
    rows = compare(issue.text, candidates, model)
    elapsed = (perf_counter() - start) * 1000
    print(f"{len(rows)} chunks | reranking only {elapsed:.2f} ms | "
          f"dense query tokens omitted {result.omitted}")
    print("Hybrid  BGE  Logit     Omitted issue/code  Citation")
    for row in rows:
        pair, loc = row.pair, row.match.location
        print(f"{pair.input_rank:6}  {row.rank:3}  {pair.logit:8.4f}  "
              f"{pair.issue_omitted:7}/{pair.code_omitted:<10}  "
              f"{ascii(loc.path)} L{loc.start_line}-L{loc.end_line}")
    return rows


def main() -> None:
    """Default to the same small snapshot and issue as the hybrid demo."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("snapshot_id", nargs="?", type=int)
    parser.add_argument("issue_number", nargs="?", type=int)
    args = parser.parse_args()
    try:
        inspect_issue(args.snapshot_id, args.issue_number)
    except psycopg.Error as error:
        parser.exit(1, f"Database read failed ({error.sqlstate or type(error).__name__}).\n")
    except (OSError, ValueError, RuntimeError) as error:
        parser.exit(1, f"{error}\n")


if __name__ == "__main__":
    main()
