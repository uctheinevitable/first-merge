"""Index one public repository snapshot into PostgreSQL."""

import argparse
from dataclasses import dataclass
from pathlib import Path

import psycopg

from backend.index.chunk_cache import ROOT, FileChunks, cached_chunks
from backend.index.documentation_chunks import DocumentationSourceError
from backend.index.fixed_chunks import FixedChunks
from backend.index.python_chunks import PythonChunk, PythonSourceError
from backend.ingest.github import GitHubError
from backend.ingest.snapshot import ROOT as ARCHIVES, Snapshot, fetch_snapshot
from database.connection import connect
from database.queries import indexing as sql


@dataclass(frozen=True, slots=True)
class IndexResult:
    snapshot_id: int
    files: int
    chunks: int
    sections: int
    cache_hits: int
    unchanged: int
    skipped: tuple[str, ...]


def _write_file(
    conn: psycopg.Connection, snapshot_id: int, path: str, result: FileChunks, replace: bool
) -> None:
    file_id = sql.save_file(conn, snapshot_id, path, result.content_hash, result.chunker_version)
    with conn.cursor() as cursor:
        if replace:
            cursor.execute("DELETE FROM chunks WHERE file_id = %s", (file_id,))
            cursor.execute("DELETE FROM documentation_sections WHERE file_id = %s", (file_id,))
        if not result.chunks:
            return
        rows = []
        for item in result.chunks:
            source = item.source
            label = source.symbol if isinstance(source, PythonChunk) else source.heading
            rows.append((file_id, item.chunk_id, label, source.start_line, source.end_line,
                         item.content_hash, source.content))
        cursor.executemany(sql.INSERT_CODE if path.endswith(".py") else sql.INSERT_DOCS, rows)


def index_snapshot(
    conn: psycopg.Connection, full_name: str, snapshot: Snapshot, *, cache_root: Path = ROOT,
    fixed: FixedChunks | None = None,
) -> IndexResult:
    """Stream files atomically. Callers select fixed windows or the original AST parser."""
    repo_id, sha = snapshot.repository_id, snapshot.commit_sha
    files = chunks = sections = hits = unchanged = 0
    skipped: list[str] = []
    with conn.transaction():
        snapshot_id = sql.begin_snapshot(conn, repo_id, full_name, sha)
        previous = sql.existing_files(conn, snapshot_id)
        for path, data in snapshot.files():
            try:
                result = cached_chunks(repo_id, sha, path, data, root=cache_root, fixed=fixed)
            except (PythonSourceError, DocumentationSourceError) as error:
                skipped.append(str(error))
                continue

            old = previous.pop(path, None)
            if old == (result.content_hash, result.chunker_version):
                unchanged += 1
            else:
                _write_file(conn, snapshot_id, path, result, replace=old is not None)
            files += 1
            hits += int(result.cached)
            if path.endswith(".py"):
                chunks += len(result.chunks)
            else:
                sections += len(result.chunks)

        # Only this commit's obsolete or unparseable paths remain in the map.
        sql.remove_stale(conn, snapshot_id, list(previous))
    return IndexResult(snapshot_id, files, chunks, sections, hits, unchanged, tuple(skipped))


def cached_source(
    conn: psycopg.Connection, snapshot_id: int, *, root: Path = ARCHIVES,
) -> tuple[str, Snapshot]:
    """Rebuild a known commit locally. Never replace a missing archive with current HEAD."""
    repo_id, name, sha = sql.snapshot_identity(conn, snapshot_id)
    archive = root / str(repo_id) / f"{sha}.zip"
    if not archive.is_file():
        raise ValueError("Cached ZIP missing. Index the repository by name to fetch its latest commit.")
    return name, Snapshot(repo_id, sha, archive, True)


def main() -> None:
    """Load only the boundary tokenizer when preparing a live snapshot."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("repository", nargs="?", help="Public GitHub owner/repo")
    parser.add_argument("--cached-id", type=int, help="Reindex a saved snapshot from its local ZIP")
    parser.add_argument("--ast", action="store_true", help="Use the original keyword-only AST index")
    args = parser.parse_args()
    if (args.repository is None) == (args.cached_id is None):
        parser.error("Supply a repository name or --cached-id, exactly one.")
    try:
        fixed = None
        if not args.ast:
            try:
                from backend.index.embeddings import JinaEncoder

                fixed = FixedChunks(JinaEncoder.load_tokenizer(offline=True))
            except (ImportError, OSError, ValueError, RuntimeError):
                parser.exit(1, "Cache Jina with python -m backend.index.embeddings or use --ast.\n")
        if args.cached_id is not None:
            with connect() as conn:
                name, snapshot = cached_source(conn, args.cached_id)
        else:
            name = args.repository
            snapshot = fetch_snapshot(name)
        print(f"Indexing {name} at {snapshot.commit_sha} ({'fixed' if fixed else 'AST'})")
        with connect() as conn:
            result = index_snapshot(conn, name, snapshot, fixed=fixed)
    except psycopg.Error as error:
        parser.exit(1, f"PostgreSQL indexing failed ({error.sqlstate or type(error).__name__}).\n")
    except (GitHubError, OSError, ValueError) as error:
        parser.exit(1, f"{error}\n")

    print(f"Snapshot ID: {result.snapshot_id}")
    print(f"Files: {result.files} | Code chunks: {result.chunks} | Doc sections: {result.sections}")
    print(f"Chunk cache hits: {result.cache_hits} | Unchanged database files: {result.unchanged}")
    print(f"Skipped files: {len(result.skipped)}")
    for message in result.skipped:
        print(message)


if __name__ == "__main__":
    main()
