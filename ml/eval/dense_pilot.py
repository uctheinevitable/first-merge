"""Run one offline hybrid validation pilot and save a separate local JSON report."""

import argparse
from dataclasses import asdict
from hashlib import sha256
from importlib.metadata import version
import json
from pathlib import Path
import platform
from shutil import disk_usage
from time import perf_counter
from uuid import uuid4

import duckdb
import psycopg
import torch

from backend.index.bm25 import INDEX_VERSION
from backend.index.chunk_cache import VERSIONS
from backend.index.embeddings import DIMENSION, MAX_TOKENS, MODEL, PROMPTS, REVISION, JinaEncoder
from backend.ingest.github import GitHubError
from backend.retrieve.fusion import DEPTH, RRF_K
from database.connection import connect
from ml.data.benchmarks import DATASETS, cached_split
from ml.data.history import cases_from_split, verify
from ml.data.split import MANIFEST, SEED, manifest_bytes, partition
from ml.eval.dense_harness import Trial, measure_hybrid
from ml.eval.harness import issue_text
from ml.eval.metrics import score_issue
from ml.eval.pilot import REPORTS
from ml.eval.verify import cached_snapshot


def estimate(trial: Trial, eligible: int, free_bytes: int) -> dict[str, int | float | str]:
    """Extrapolate one serial cold rebuild per issue, with one scratch index at a time."""
    return {
        "eligible_issues": eligible,
        "index_and_search_minutes": eligible * (trial.index_seconds + trial.search_ms / 1000) / 60,
        "one_scratch_bytes": sum(trial.storage_bytes.values()),
        "retained_embedding_bytes_without_reuse": eligible * trial.storage_bytes["embeddings"],
        "workspace_free_bytes_after_cleanup": free_bytes,
        "assumption": "Same size and speed per issue. Excludes startup, downloads, verification, "
                      "WAL and saved results. Check the PostgreSQL drive separately.",
    }


def _progress(done: int, total: int) -> None:
    if done == total or done % 512 == 0:
        print(f"Indexed {done}/{total} code chunks", flush=True)


def pilot(index: int, batch_size: int) -> dict[str, object]:
    """Verify the frozen split and original ZIP before loading the local model."""
    train, test = (cached_split(dataset) for dataset in DATASETS)
    split = partition(train, test)
    manifest = manifest_bytes(split)
    if manifest != MANIFEST.read_bytes():
        raise ValueError("Regenerated split differs from the frozen manifest")
    cases = cases_from_split(train, split)
    if not 1 <= index <= len(cases) or batch_size < 1:
        raise ValueError("Choose a frozen position and positive batch size")
    case = cases[index - 1]
    if case.error or not case.targets:
        raise ValueError(case.error or "No eligible target at this position")
    row = case.instance
    text = issue_text(train, row)
    snapshot = cached_snapshot(case)
    verify(case, snapshot)
    print(f"Validation position {index}: {row.instance_id} at {row.base_commit}", flush=True)
    start = perf_counter()
    encoder = JinaEncoder.load(offline=True)
    device = encoder.model.device
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    load_seconds = perf_counter() - start
    with connect(testing=True) as scratch:
        trial = measure_hybrid(
            scratch, row, snapshot, text, encoder, root=REPORTS, batch_size=batch_size,
            progress=_progress,
        )

    # Only the scoring stage sees repair paths. This pilot never updates the
    # dashboard or the completed BM25 validation run.
    targets = sorted({edit.path for edit in case.targets})
    paths = [item.path for item in trial.predictions]
    score = score_issue(targets, paths, candidate_chunks=paths, latency_ms=trial.search_ms)
    if score is None:
        raise ValueError("Missing eligible pilot targets")
    eligible = sum(bool(item.targets) and not item.error for item in cases)
    return {
        "scope": "One-issue validation pilot", "index": index, **asdict(row),
        "manifest_sha256": sha256(manifest).hexdigest(), "seed": SEED,
        "dataset": DATASETS[0].name, "dataset_revision": DATASETS[0].revision,
        "settings": {
            "model": MODEL, "revision": REVISION, "batch_size": batch_size,
            "dtype": str(encoder.model.dtype), "token_limit": MAX_TOKENS, "prompts": PROMPTS,
            "dimensions": DIMENSION, "pooling": "last real token, L2 normalized",
            "query": "problem_statement", "passage": "path plus code", "chunkers": VERSIONS,
            "bm25_index": INDEX_VERSION, "depth": DEPTH, "rrf_k": RRF_K, "tie_break": "uuid",
            "packages": {name: version(name) for name in ("torch", "transformers", "bm25s", "qdrant-client")},
        },
        "hardware": {
            "device": str(device), "cpu": platform.processor(), "os": platform.platform(),
            "python": platform.python_version(), "cuda": torch.version.cuda,
            "gpu": torch.cuda.get_device_name(device) if device.type == "cuda" else None,
        },
        "archive_bytes": snapshot.archive.stat().st_size, "load_seconds": load_seconds,
        "index_seconds": trial.index_seconds, "trial": asdict(trial),
        "targets": targets, "top_files": list(dict.fromkeys(paths))[:5], "score": asdict(score),
        "rough_estimate": estimate(trial, eligible, disk_usage(REPORTS).free),
    }


def save_report(report: dict[str, object], root: Path = REPORTS) -> Path:
    """Keep every batch trial separately. Publish only completely written JSON."""
    root.mkdir(parents=True, exist_ok=True)
    target = root / f"dense-pilot-{uuid4().hex}.json"
    temp = target.with_suffix(".tmp")
    try:
        temp.write_text(json.dumps(report, default=str, allow_nan=False, indent=2) + "\n",
                        encoding="utf-8")
        temp.replace(target)
    finally:
        temp.unlink(missing_ok=True)
    return target


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--index", type=int, default=1, help="One-based frozen position")
    parser.add_argument("--batch-size", type=int, default=4)
    args = parser.parse_args()
    try:
        report = pilot(args.index, args.batch_size)
        target = save_report(report)
        # Keep the full evidence on disk without printing fifty citation records.
        summary = json.loads(target.read_text(encoding="utf-8"))
        summary["trial"]["candidates"] = len(summary["trial"].pop("predictions"))
        summary.pop("settings")
        print(f"Batch size {args.batch_size}")
        print(json.dumps(summary, indent=2))
        print(f"Report: {target}")
    except psycopg.Error as error:
        parser.exit(1, f"PostgreSQL pilot failed ({error.sqlstate or type(error).__name__}).\n")
    except (GitHubError, OSError, RuntimeError, ValueError, duckdb.Error) as error:
        parser.exit(1, f"Pilot stopped: {error}\n")


if __name__ == "__main__":
    main()
