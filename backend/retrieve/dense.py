"""Search one indexed commit for code related to a cached open GitHub issue."""

import argparse
from dataclasses import dataclass
from pathlib import Path
from uuid import UUID

import psycopg

from backend.index.embedding_cache import ROOT as EMBEDDINGS
from backend.index.embeddings import JinaEncoder
from backend.index.vector_store import ROOT, open_code_index
from backend.retrieve.bm25 import Match
from database.connection import connect
from database.queries import retrieval as sql
from database.queries.bm25 import collections


@dataclass(frozen=True)
class DenseResult:
    """Keep the commit and input coverage beside the ranked chunk citations."""

    issue: sql.Issue
    size: int
    reused: bool
    omitted_tokens: int
    matches: list[Match]


def citations(
    snapshot_id: int, issue: sql.Issue, ranked: list[tuple[UUID, float]],
) -> list[Match]:
    """Resolve ranked IDs in order and reject stale issue or snapshot evidence."""
    # Reopen PostgreSQL after potentially long inference. Never substitute a newer
    # commit or use a vector payload for line numbers.
    with connect() as conn:
        current = sql.load_issue(conn, snapshot_id, issue.number)
        sources = sql.sources(conn, snapshot_id, [key for key, _ in ranked])
    if current != issue or any(key not in sources for key, _ in ranked):
        raise ValueError("Issue or snapshot changed during retrieval. Retry the search.")
    return [Match(key, score, *sources[key]) for key, score in ranked]


def rank_code(
    encoder: JinaEncoder, rows: list[tuple[UUID, str]], text: str, *,
    limit: int, root: Path = ROOT, cache_root: Path = EMBEDDINGS,
) -> tuple[list[tuple[UUID, float]], bool, int]:
    """Return dense scores, index reuse and omitted query tokens for shared rows."""
    query = encoder.encode(text, "query")
    with open_code_index(encoder, rows, root=root, cache_root=cache_root) as index:
        ranked = index.rank(query, limit)
        return ranked, index.reused, query.total_tokens - query.used_tokens


def retrieve_issue(
    encoder: JinaEncoder, snapshot_id: int, number: int, *, limit: int = 50,
    root: Path = ROOT, cache_root: Path = EMBEDDINGS,
) -> DenseResult:
    """Search path-prefixed code using only the issue title and body as query."""
    with connect() as conn:
        issue = sql.load_issue(conn, snapshot_id, number)
        rows = collections(conn, snapshot_id)["code"]
    ranked, reused, omitted = rank_code(
        encoder, rows, issue.text, limit=limit, root=root, cache_root=cache_root,
    )
    return DenseResult(issue, len(rows), reused, omitted, citations(snapshot_id, issue, ranked))


def main() -> None:
    """Default to a small live example. Pass both IDs to repeat a specific search."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("snapshot_id", type=int, nargs="?")
    parser.add_argument("issue_number", type=int, nargs="?")
    parser.add_argument("--limit", type=int, default=5)
    args = parser.parse_args()
    if (args.snapshot_id is None) != (args.issue_number is None) or args.limit < 1:
        parser.error("Supply both IDs or neither, and a positive limit.")
    try:
        snapshot, number = args.snapshot_id, args.issue_number
        if snapshot is None:
            with connect() as conn:
                snapshot, number = sql.smallest_search(conn)
        print(f"Snapshot {snapshot}, issue #{number}", flush=True)
        result = retrieve_issue(JinaEncoder.load(offline=True), snapshot, number, limit=args.limit)
    except psycopg.Error as error:
        parser.exit(1, f"Database read failed ({error.sqlstate or type(error).__name__}).\n")
    except (OSError, ValueError, RuntimeError) as error:
        parser.exit(1, f"{error}\n")

    issue = result.issue
    print(f"{ascii(issue.repository)} at {issue.commit_sha} | {ascii(issue.title)}")
    print(f"Qdrant: {result.size} code chunks ({'reused' if result.reused else 'built'})")
    print(f"Query tokens omitted: {result.omitted_tokens}")
    for rank, hit in enumerate(result.matches, 1):
        loc = hit.location
        print(f"{rank}. cosine {hit.score:.4f} {ascii(loc.path)} "
              f"L{loc.start_line}-L{loc.end_line} {ascii(loc.label or '')}")
    if not result.matches:
        print("No indexed code chunks.")


if __name__ == "__main__":
    main()
