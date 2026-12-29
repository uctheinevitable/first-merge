"""Benchmark one frozen validation issue. No bulk downloads or training."""

import argparse
from dataclasses import asdict
from hashlib import sha256
from importlib.metadata import version
import json
import platform
from shutil import disk_usage
from time import perf_counter

import duckdb
import psycopg

from backend.index.bm25 import INDEX_VERSION
from backend.index.chunk_cache import VERSIONS
from backend.ingest.github import GitHubError
from backend.ingest.snapshot import fetch_snapshot
from database.connection import connect
from database.queries.evaluation import finish_run, save_result, start_run
from ml.data.benchmarks import CACHE, DATASETS, acquire
from ml.data.history import Case, load_cases, verify
from ml.data.split import MANIFEST, SEED
from ml.eval.harness import DEPTH, Measurement, issue_text, measure
from ml.eval.metrics import score_issue, summarize


REPORTS = CACHE.parent / "benchmarks" / "evaluation"


def persist(
    conn: psycopg.Connection, case: Case, result: Measurement, *,
    manifest_hash: str, settings: dict[str, object],
) -> int:
    """Publish a complete single-issue trial only after the scratch index is gone."""
    dataset = DATASETS[0]
    with conn.transaction():
        run = start_run(
            conn, method="bm25", dataset=dataset.name, dataset_revision=dataset.revision,
            split_name="validation-pilot", manifest_sha256=manifest_hash, seed=SEED,
            expected_count=1, settings=settings,
            hardware={"device": "cpu", "processor": platform.processor(),
                      "machine": platform.machine(), "os": platform.platform()},
        )
        # BM25 has no reranking stage. Keeping both orders enables later comparisons.
        save_result(
            conn, run, case.instance, targets=tuple(edit.path for edit in case.targets),
            candidates=result.predictions, final=result.predictions, latency_ms=result.latency_ms,
        )
        finish_run(conn, run)
    return run


def pilot(index: int) -> dict[str, object]:
    """Use the original one-based position, including exclusions, to prevent sample drift."""
    cases = load_cases()
    if not 1 <= index <= len(cases):
        raise ValueError("Index outside the frozen validation sample")
    case = cases[index - 1]
    if case.error or not case.targets:
        raise ValueError(case.error or "No Python target at this position. No run created.")
    row = case.instance
    text = issue_text(acquire(DATASETS[0])[0], row)
    manifest_hash = sha256(MANIFEST.read_bytes()).hexdigest()
    REPORTS.mkdir(parents=True, exist_ok=True)
    start = perf_counter()
    snapshot = fetch_snapshot(row.repo, base_commit=row.base_commit)
    fetch_seconds = perf_counter() - start
    verify(case, snapshot)
    with connect(testing=True) as scratch:
        result = measure(scratch, row, snapshot, text, root=REPORTS)

    paths = [item.path for item in result.predictions]
    targets = sorted({edit.path for edit in case.targets})
    score = score_issue(targets, paths, candidate_chunks=paths, latency_ms=result.latency_ms)
    archive = snapshot.archive.stat().st_size
    eligible = sum(bool(item.targets) for item in cases)
    commits = {(item.instance.repo, item.instance.base_commit) for item in cases if item.targets}
    # Estimate retained ZIPs separately from the one-at-a-time scratch working set.
    scratch_bytes = result.postgres_bytes + result.cache_bytes
    settings = {
        "validation_index": index, "bm25s": version("bm25s"), "index_version": INDEX_VERSION,
        "chunkers": VERSIONS, "python": platform.python_version(), "depth": DEPTH,
        "query": "problem_statement", "collection": "code", "tie_break": "uuid",
        "timing_scope": "Tokenization, ranking and citation lookup with indexes in memory",
        "indexing_seconds": result.indexing_seconds, "files": result.files,
        "code_chunks": result.chunks, "doc_sections": result.sections,
        "skipped_files": len(result.skipped), "archive_bytes": archive,
        "temporary_cache_bytes": result.cache_bytes, "temporary_postgres_bytes": result.postgres_bytes,
    }
    with connect() as destination:
        run = persist(destination, case, result, manifest_hash=manifest_hash, settings=settings)
    return {
        "run_id": run, "scope": "One-issue validation subset", **asdict(row),
        "manifest_sha256": manifest_hash, "settings": settings,
        "archive_cached": snapshot.cached, "fetch_seconds": fetch_seconds,
        "skipped": result.skipped, "targets": targets, "top_files": list(dict.fromkeys(paths))[:5],
        "predictions": len(paths), "metrics": asdict(summarize([score])),
        "rough_estimate": {
            "eligible_issues": eligible, "distinct_snapshots": len(commits),
            "index_and_search_seconds": eligible * (result.indexing_seconds + result.latency_ms / 1000),
            "all_archive_bytes": len(commits) * archive,
            "one_scratch_index_bytes": scratch_bytes,
            "workspace_free_bytes": disk_usage(REPORTS).free,
            "assumption": "Same size and speed as this issue. Excludes network, WAL and saved results.",
        },
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--index", type=int, default=1, help="One-based validation position")
    args = parser.parse_args()
    try:
        report = pilot(args.index)
        output = json.dumps(report, indent=2)
        print(output)
        target = REPORTS / f"pilot-{report['run_id']}.json"
        target.write_text(output + "\n", encoding="utf-8")
        print(f"Report: {target}")
    except psycopg.Error as error:
        parser.exit(1, f"PostgreSQL pilot failed ({error.sqlstate or type(error).__name__}).\n")
    except (GitHubError, OSError, ValueError, duckdb.Error) as error:
        parser.exit(1, f"Pilot stopped: {error}\n")


if __name__ == "__main__":
    main()
