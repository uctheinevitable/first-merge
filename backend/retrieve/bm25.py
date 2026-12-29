"""List cached open issues or rank a snapshot's code and docs for one issue."""

import argparse
from dataclasses import dataclass
from heapq import nsmallest
from pathlib import Path
from uuid import UUID

import psycopg

from backend.index.bm25 import ROOT, SearchIndex, build_indexes
from backend.index.tokenizer import tokenize
from database.connection import connect
from database.queries import retrieval as sql


@dataclass(frozen=True)
class Match:
    chunk_id: UUID
    score: float
    location: sql.Location
    content: str


def rank(index: SearchIndex, terms: list[str], limit: int = 5) -> list[tuple[UUID, float]]:
    """Keep positive scores only. UUID breaks ties independently of row order."""
    if index.model is None or not terms or limit <= 0:
        return []
    scores = index.model.get_scores(terms)
    matches = (
        (key, float(score))
        for key, score in zip(index.chunk_ids, scores, strict=True)
        if score > 0
    )
    return nsmallest(limit, matches, key=lambda pair: (-pair[1], pair[0]))


def retrieve_issue(
    conn: psycopg.Connection, snapshot_id: int, number: int, *,
    root: Path = ROOT, limit: int = 5,
) -> dict[str, list[Match]]:
    issue = sql.load_issue(conn, snapshot_id, number)
    return retrieve_terms(conn, snapshot_id, tokenize(issue.text), root=root, limit=limit)


def retrieve_terms(
    conn: psycopg.Connection, snapshot_id: int, terms: list[str], *,
    root: Path = ROOT, limit: int = 5,
) -> dict[str, list[Match]]:
    indexes = build_indexes(conn, snapshot_id, root=root)
    ranked = {kind: rank(index, terms, limit) for kind, index in indexes.items()}
    ids = [key for hits in ranked.values() for key, _ in hits]
    sources = sql.sources(conn, snapshot_id, ids) if ids else {}
    if any(key not in sources for key in ids):
        raise ValueError("Snapshot changed during retrieval. Retry the search.")
    return {
        kind: [Match(key, score, *sources[key]) for key, score in hits]
        for kind, hits in ranked.items()
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("snapshot_id", type=int)
    parser.add_argument("issue_number", type=int, nargs="?", help="Omit to list recent issues")
    args = parser.parse_args()
    try:
        with connect() as conn:
            if args.issue_number is None:
                issues = sql.list_issues(conn, args.snapshot_id)
                if not issues:
                    parser.exit(1, "Check the snapshot ID and sync issues on the board.\n")
                for number, title in issues:
                    print(f"#{number} {ascii(title)}")
                return
            results = retrieve_issue(conn, args.snapshot_id, args.issue_number)
    except psycopg.Error as error:
        parser.exit(1, f"Database read failed ({error.sqlstate or type(error).__name__}).\n")
    except (OSError, ValueError) as error:
        parser.exit(1, f"{error}\n")

    for kind, matches in results.items():
        print(f"{kind} ({len(matches)})")
        if not matches:
            print("  No matching terms.")
        for position, match in enumerate(matches, 1):
            loc = match.location
            print(f"  {position}. {match.score:.4f} {ascii(loc.path)} "
                  f"L{loc.start_line}-L{loc.end_line} {ascii(loc.label or '')}")


if __name__ == "__main__":
    main()
