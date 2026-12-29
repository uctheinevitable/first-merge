"""Measure one pinned ZIP with fresh and reused indexing state."""

import argparse
from dataclasses import asdict, dataclass
from datetime import UTC, datetime
from hashlib import sha256
from io import BytesIO, StringIO
import json
from pathlib import Path
from shutil import disk_usage
from tempfile import TemporaryDirectory
from time import perf_counter
import tokenize

import psycopg

from backend.index.pipeline import IndexResult, index_snapshot
from backend.ingest.github import GitHubError
from backend.ingest.snapshot import Snapshot, fetch_snapshot
from database.connection import connect
from database.migrate import migrate
from database.queries import benchmark as sql


REPORTS = Path(__file__).resolve().parents[2] / "caches" / "benchmarks"


class VerificationError(Exception):
    """The stored index disagrees with the pipeline or source archive."""


@dataclass(frozen=True, slots=True)
class Measurement:
    seconds: float
    result: IndexResult
    cache_bytes: int
    postgres_bytes: int


def _measure(
    conn: psycopg.Connection, name: str, snapshot: Snapshot, cache: Path
) -> Measurement:
    start = perf_counter()
    result = index_snapshot(conn, name, snapshot, cache_root=cache)
    seconds = perf_counter() - start
    saved = sql.counts(conn, result.snapshot_id)
    if saved != (result.files, result.chunks, result.sections):
        raise VerificationError("PostgreSQL counts differ from the indexing summary.")
    if not result.files:
        raise VerificationError("No source files were indexed.")
    size = sum(entry.stat().st_size for entry in cache.rglob("*.cache"))
    return Measurement(seconds, result, size, sql.storage_bytes(conn))


def _verify_sources(conn: psycopg.Connection, snapshot: Snapshot, result: IndexResult) -> int:
    """Check every stored citation against the original bytes outside the timed runs."""
    files = {path: (key, digest) for key, path, digest in
             conn.execute(sql.FILE_ROWS, (result.snapshot_id,))}
    checked = skipped = 0
    for path, data in snapshot.files():
        if path not in files:
            skipped += 1
            continue
        key, digest = files.pop(path)
        if sha256(data).hexdigest() != digest:
            raise VerificationError(f"File hash mismatch in {ascii(path)}.")
        encoding = "utf-8-sig"
        if path.endswith(".py"):
            encoding, _ = tokenize.detect_encoding(BytesIO(data).readline)
        lines = StringIO(data.decode(encoding), newline="").readlines()
        for start, end, content_hash, content in conn.execute(sql.SOURCE_ROWS, (key, key)):
            if (not 1 <= start <= end <= len(lines)
                    or "".join(lines[start - 1:end]) != content
                    or sha256(content.encode("utf-8")).hexdigest() != content_hash):
                raise VerificationError(f"Citation mismatch in {ascii(path)} L{start}-L{end}.")
            checked += 1
    if files or skipped != len(result.skipped) or checked != result.chunks + result.sections:
        raise VerificationError("Snapshot coverage differs from the indexing summary.")
    return checked


def benchmark(
    conn: psycopg.Connection, name: str, snapshot: Snapshot, *, root: Path = REPORTS
) -> Path:
    if conn.info.dbname != "firstmerge_test":
        raise VerificationError("Benchmarks require firstmerge_test.")
    root.mkdir(parents=True, exist_ok=True)
    started = datetime.now(UTC)
    free = disk_usage(root).free
    with TemporaryDirectory(dir=root) as folder, conn.transaction(force_rollback=True):
        conn.execute("CREATE SCHEMA indexing_benchmark")
        conn.execute("SET LOCAL search_path TO indexing_benchmark")
        migrate(conn)
        cache = Path(folder)
        fresh = _measure(conn, name, snapshot, cache)
        repeat = _measure(conn, name, snapshot, cache)
        a, b = fresh.result, repeat.result
        if (a.snapshot_id != b.snapshot_id or a.skipped != b.skipped
                or (a.files, a.chunks, a.sections) != (b.files, b.chunks, b.sections)
                or b.cache_hits != b.files or b.unchanged != b.files):
            raise VerificationError("Repeat indexing did not reuse the same snapshot and files.")
        verified = _verify_sources(conn, snapshot, b)

    archive_bytes = snapshot.archive.stat().st_size
    report = {
        "repository": name, "repository_id": snapshot.repository_id,
        "commit_sha": snapshot.commit_sha, "started_utc": started.isoformat(),
        "timing_scope": "index_snapshot only, excluding download, setup, commit and verification",
        "fresh": asdict(fresh), "repeat": asdict(repeat),
        "verified_citations": verified,
        "archive_bytes": archive_bytes,
        "fresh_total_bytes": archive_bytes + fresh.cache_bytes + fresh.postgres_bytes,
        "workspace_free_bytes_before_indexing": free,
    }
    target = root / f"{snapshot.repository_id}-{started:%Y%m%dT%H%M%S%fZ}.json"
    target.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    return target


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("repository", help="One public GitHub owner/repo")
    args = parser.parse_args()
    try:
        snapshot = fetch_snapshot(args.repository)
        print(f"Benchmarking {args.repository} at {snapshot.commit_sha}")
        with connect(testing=True) as conn:
            target = benchmark(conn, args.repository, snapshot)
        print(target.read_text(encoding="utf-8"))
        print(f"Report: {target}")
    except psycopg.Error as error:
        parser.exit(1, f"PostgreSQL benchmark failed ({error.sqlstate or type(error).__name__}).\n")
    except (GitHubError, OSError, ValueError, VerificationError) as error:
        parser.exit(1, f"{error}\n")


if __name__ == "__main__":
    main()
