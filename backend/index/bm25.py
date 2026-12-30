"""Build or reuse separate code and documentation indexes for a stored snapshot."""

import argparse
from dataclasses import dataclass
from hashlib import sha256
from importlib.metadata import version
from pathlib import Path
from tempfile import TemporaryDirectory
from uuid import UUID

import bm25s
import psycopg

from backend.index.tokenizer import tokenize
from database.connection import connect
from database.queries.bm25 import collections


ROOT = Path(__file__).resolve().parents[2] / "caches" / "bm25"
# Bump when tokenization or scoring settings change.
INDEX_VERSION = "v1"


@dataclass(frozen=True)
class SearchIndex:
    chunk_ids: tuple[UUID, ...]
    model: bm25s.BM25 | None
    cached: bool


def _build(rows: list[tuple[UUID, str]], folder: Path) -> SearchIndex:
    if not rows:
        return SearchIndex((), None, False)

    # BM25 returns row positions. Bind the exact ordered ID map to the cache key.
    ids = tuple(chunk_id for chunk_id, _ in rows)
    digest = sha256(f"{INDEX_VERSION}:{version('bm25s')}".encode())
    for chunk_id, text in rows:
        digest.update(chunk_id.bytes)
        digest.update(sha256(text.encode()).digest())
    target = folder / digest.hexdigest()
    if target.is_dir():
        model = bm25s.BM25.load(str(target), show_progress=False)
        return SearchIndex(ids, model, True)

    tokens = [tokenize(text) for _, text in rows]
    if not any(tokens):
        return SearchIndex((), None, False)
    model = bm25s.BM25()
    model.index(tokens, show_progress=False)

    # Publish only complete indexes, even if two requests build the same key.
    folder.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=folder) as temp:
        staging = Path(temp) / "index"
        model.save(str(staging), show_progress=False)
        try:
            staging.rename(target)
        except OSError:
            if not target.is_dir():
                raise
    return SearchIndex(ids, model, False)


def build_code_index(rows: list[tuple[UUID, str]], *, root: Path = ROOT) -> SearchIndex:
    """Reuse the code cache when both retrievers share one set of snapshot rows."""
    return _build(rows, root / "code")


def build_indexes(
    conn: psycopg.Connection, snapshot_id: int, *, root: Path = ROOT
) -> dict[str, SearchIndex]:
    """Read a single snapshot for both keyword collections."""
    return build_collections(collections(conn, snapshot_id), root=root)


def build_collections(
    rows: dict[str, list[tuple[UUID, str]]], *, root: Path = ROOT,
) -> dict[str, SearchIndex]:
    """Share the exact ordered code inputs with vector ranking."""
    return {kind: _build(items, root / kind) for kind, items in rows.items()}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("snapshot_id", type=int, help="Snapshot ID from backend.index.pipeline")
    args = parser.parse_args()
    try:
        with connect() as conn:
            indexes = build_indexes(conn, args.snapshot_id)
    except psycopg.Error as error:
        parser.exit(1, f"PostgreSQL read failed ({error.sqlstate or type(error).__name__}).\n")
    except (OSError, ValueError) as error:
        parser.exit(1, f"{error}\n")

    print(f"Snapshot ID: {args.snapshot_id}")
    for kind, index in indexes.items():
        status = "cache hit" if index.cached else "built"
        if index.model is None:
            status = "empty"
        print(f"{kind}: {len(index.chunk_ids)} ({status})")


if __name__ == "__main__":
    main()
