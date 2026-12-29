"""Run or resume the frozen BM25 validation subset, one historical snapshot at a time."""

import argparse
from datetime import UTC, datetime, timedelta
from hashlib import sha256
from importlib.metadata import version
import json
import platform
from typing import TypedDict

import duckdb
import psycopg
from psycopg.types.json import Jsonb

from backend.index.bm25 import INDEX_VERSION
from backend.index.chunk_cache import VERSIONS
from backend.ingest.github import GitHubClient, GitHubError, RateLimited
from backend.ingest.snapshot import fetch_snapshot
from database.connection import connect
from database.queries.evaluation import finish_run, save_result, start_run
from ml.data.benchmarks import CACHE, DATASETS, acquire
from ml.data.history import Case, load_cases, verify
from ml.data.split import MANIFEST, SEED
from ml.eval.harness import DEPTH, Measurement, issue_text, measure
from ml.eval.report import clues, report


REPORTS = CACHE.parent / "benchmarks" / "evaluation"


class Configuration(TypedDict):
    method: str
    dataset: str
    dataset_revision: str
    split_name: str
    manifest_sha256: str
    seed: int
    expected_count: int
    settings: dict[str, object]
    hardware: dict[str, object]


def configuration(texts: dict[str, str], digest: str) -> Configuration:
    """Keep the query labels for reporting, without duplicating the issue bodies."""
    source = DATASETS[0]
    return {
        "method": "bm25", "dataset": source.name, "dataset_revision": source.revision,
        "split_name": "validation", "manifest_sha256": digest, "seed": SEED,
        "expected_count": len(texts),
        "settings": {
            "protocol": 1, "bm25s": version("bm25s"), "index_version": INDEX_VERSION,
            "chunkers": VERSIONS, "python": platform.python_version(), "depth": DEPTH,
            "query": "problem_statement", "collection": "code", "tie_break": "uuid",
            "timing_scope": "Tokenization, ranking and citation lookup with indexes in memory",
            "clues": {key: clues(text) for key, text in texts.items()},
        },
        "hardware": {"device": "cpu", "processor": platform.processor(),
                     "machine": platform.machine(), "os": platform.platform()},
    }


def evaluate(case: Case, text: str) -> Measurement:
    """Check old lines independently of ranking and release the index before saving."""
    row = case.instance
    snapshot = fetch_snapshot(row.repo, base_commit=row.base_commit)
    verify(case, snapshot)
    with connect(testing=True) as scratch:
        return measure(scratch, row, snapshot, text, root=REPORTS)


def record(conn: psycopg.Connection, run: int, case: Case, text: str) -> str:
    """Leave interrupted work pending. Persist exclusions and case-specific failures."""
    targets = tuple(edit.path for edit in case.targets)
    if case.error or not targets:
        save_result(conn, run, case.instance, targets=targets, error=case.error)
        return "patch error" if case.error else "no target"
    try:
        result = evaluate(case, text)
    except RateLimited:
        raise
    except GitHubError as error:
        # Connectivity and authorization failures affect the entire batch.
        if not any(marker in str(error) for marker in
                   ("HTTP 404", "HTTP 422", "exceeds the download limit", "exceeds the size limit")):
            raise
        reason = f"Snapshot: {error}"
    except ValueError as error:
        reason = f"Verification or indexing: {error}"
    else:
        save_result(conn, run, case.instance, targets=targets, candidates=result.predictions,
                    final=result.predictions, latency_ms=result.latency_ms)
        return f"scored in {result.latency_ms:.2f} ms, indexed in {result.indexing_seconds:.2f} s"
    save_result(conn, run, case.instance, targets=targets, error=reason)
    return reason


def show_status(conn: psycopg.Connection) -> None:
    """Read committed checkpoints without loading datasets or contacting GitHub."""
    rows = conn.execute("""
        SELECT r.id, r.status, r.expected_count, count(e.id),
               count(*) FILTER (WHERE e.outcome = 'scored'),
               count(*) FILTER (WHERE e.outcome = 'no_target'),
               count(*) FILTER (WHERE e.outcome = 'error')
        FROM evaluation_runs r LEFT JOIN evaluation_results e ON e.run_id = r.id
        WHERE r.method = 'bm25' AND r.split_name = 'validation'
        GROUP BY r.id ORDER BY r.id DESC
    """).fetchall()
    if not rows:
        print("No BM25 validation runs found in this database.")
    for run, status, expected, saved, scored, excluded, errors in rows:
        print(f"Run {run} ({status}) | {saved}/{expected} saved | {scored} scored | "
              f"{excluded} excluded | {errors} errors | {expected - saved} pending")
        if status == "running":
            print(f"python -m ml.eval.baseline --resume {run}")


def find_run(conn: psycopg.Connection, config: Configuration) -> int:
    """Never guess between compatible trials or start a new one on a resume request."""
    rows = conn.execute("""
        SELECT id FROM evaluation_runs
        WHERE status = 'running' AND method = %(method)s AND split_name = %(split_name)s
          AND dataset = %(dataset)s AND dataset_revision = %(dataset_revision)s
          AND manifest_sha256 = %(manifest_sha256)s AND seed = %(seed)s
          AND expected_count = %(expected_count)s AND settings = %(settings)s
          AND hardware = %(hardware)s ORDER BY id
    """, {**config, "settings": Jsonb(config["settings"]), "hardware": Jsonb(config["hardware"])}).fetchall()
    if len(rows) != 1:
        choices = ", ".join(str(row[0]) for row in rows) or "none"
        raise ValueError(f"Compatible unfinished run IDs: {choices}. "
                         "Check python -m ml.eval.baseline --status before selecting an ID.")
    return rows[0][0]


def execute(
    conn: psycopg.Connection, cases: list[Case], texts: dict[str, str],
    digest: str, resume: int | None = None, *, auto_resume: bool = False,
) -> dict[str, object]:
    """The CLI uses autocommit so each save_result transaction is a durable checkpoint."""
    keys = {case.instance.instance_id for case in cases}
    if not cases or len(keys) != len(cases) or keys != texts.keys():
        raise ValueError("Expected one query per frozen instance")
    config = configuration(texts, digest)
    if auto_resume:
        resume = find_run(conn, config)
    if resume is None:
        run = start_run(conn, **config)
    else:
        run = resume
        cursor = conn.execute("""
            SELECT method, dataset, dataset_revision, split_name, manifest_sha256,
                   seed, expected_count, settings, hardware, status
            FROM evaluation_runs WHERE id = %s
        """, (run,))
        row = cursor.fetchone()
        if row is None or cursor.description is None:
            raise ValueError("Unknown run ID. Check python -m ml.eval.baseline --status")
        previous = dict(zip((column.name for column in cursor.description), row, strict=True))
        status = previous.pop("status")
        if previous != config:
            raise ValueError("Run does not match the frozen sample, settings or hardware")
        if status == "completed":
            return report(conn, run)
        if status != "running":
            raise ValueError("Only running trials can resume")
    print(f"Run {run}. Resume with python -m ml.eval.baseline --resume {run}", flush=True)
    saved = {row[0] for row in conn.execute(
        "SELECT instance_id FROM evaluation_results WHERE run_id = %s", (run,)
    )}
    if not saved <= keys:
        raise ValueError("Saved results include an unexpected instance")
    print(f"{len(saved)}/{len(cases)} already saved. Skipping those positions.", flush=True)
    try:
        for index, case in enumerate(cases, 1):
            key = case.instance.instance_id
            if key in saved:
                continue
            print(f"[{index}/{len(cases)}] {key!r}", flush=True)
            print(record(conn, run, case, texts[key]), flush=True)
        finish_run(conn, run)
        return report(conn, run)
    except (Exception, KeyboardInterrupt):
        # The transaction for the interrupted issue may or may not have committed.
        # Re-read the database on restart instead of advancing an in-memory counter.
        print(f"Resume with python -m ml.eval.baseline --resume {run}", flush=True)
        raise


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--status", action="store_true", help="Show local checkpoints only")
    mode.add_argument("--resume", nargs="?", const="auto", metavar="ID",
                      help="Continue the unique matching run or specify its database ID")
    args = parser.parse_args()
    automatic = args.resume == "auto"
    if args.resume is not None and not automatic and not args.resume.isdecimal():
        parser.error("Use --resume alone or with a numeric database run ID")
    resume = int(args.resume) if args.resume is not None and not automatic else None
    try:
        print("GitHub API token:", "configured (unverified)" if GitHubClient().token_configured
              else "not configured (anonymous requests)")
        if args.status:
            with connect() as conn:
                show_status(conn)
            return
        cases = load_cases()
        path, _ = acquire(DATASETS[0])
        texts = {case.instance.instance_id: issue_text(path, case.instance) for case in cases}
        digest = sha256(MANIFEST.read_bytes()).hexdigest()
        REPORTS.mkdir(parents=True, exist_ok=True)
        with connect() as conn:
            conn.autocommit = True
            data = execute(conn, cases, texts, digest, resume, auto_resume=automatic)
        output = REPORTS / f"baseline-{data['run_id']}.json"
        output.write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")
        print(json.dumps({k: v for k, v in data.items() if not k.startswith("by_")}, indent=2))
        print(f"Report: {output}")
    except KeyboardInterrupt:
        parser.exit(130, "Stopped. Resume the printed run ID to keep saved results.\n")
    except RateLimited as error:
        retry = (datetime.now(UTC) + timedelta(seconds=error.retry_after)).astimezone()
        parser.exit(1, f"Paused. {error} Retry at or after {retry:%Y-%m-%d %H:%M:%S %z} local time.\n")
    except psycopg.Error as error:
        parser.exit(1, f"PostgreSQL error ({error.sqlstate or type(error).__name__}).\n")
    except (GitHubError, OSError, ValueError, duckdb.Error) as error:
        parser.exit(1, f"Baseline stopped: {error}\n")


if __name__ == "__main__":
    main()
