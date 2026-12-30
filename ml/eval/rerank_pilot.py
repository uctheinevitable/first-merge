"""Compare hybrid and BGE on one frozen validation issue with known repair paths."""

import argparse
from dataclasses import asdict
from hashlib import sha256
import json
from time import perf_counter
from uuid import uuid4

import duckdb
import psycopg

from backend.index.embeddings import JinaEncoder
from backend.index.fixed_chunks import FixedChunks
from backend.retrieve.bm25 import Match
from backend.retrieve.fusion import DEPTH
from backend.retrieve.reranker import MAX_TOKENS, MODEL, REVISION, Reranker
from database.connection import connect
from ml.data.benchmarks import DATASETS, cached_split
from ml.data.history import cases_from_split, verify
from ml.data.split import MANIFEST, manifest_bytes, partition
from ml.eval.checkpoints import BATCH_SIZE, settings
from ml.eval.dense_harness import measure_retrieval
from ml.eval.harness import issue_text
from ml.eval.metrics import score_issue
from ml.eval.pilot import REPORTS
from ml.eval.rerank_issue import Movement, compare
from ml.eval.verify import cached_snapshot


def evaluate(
    targets: set[str], rows: list[Movement], search_ms: float, rerank_ms: float,
) -> dict[str, object]:
    """Score distinct files only after both orders are fixed. Never serialize source text."""
    if not targets or not 1 <= len(rows) <= DEPTH:
        raise ValueError("Expected repair targets and a nonempty top-50 shortlist")
    original = sorted(rows, key=lambda row: row.pair.input_rank)
    candidates = [row.match.location.path for row in original]

    def metrics(order: list[Movement], elapsed: float) -> dict[str, object]:
        paths = [row.match.location.path for row in order]
        score = score_issue(targets, paths, candidate_chunks=candidates, latency_ms=elapsed)
        assert score is not None
        return {
            "top_files": list(dict.fromkeys(paths))[:5],
            "all_targets_at_5": score.hits_at_5 == score.target_count,
            "recall_at_5": score.hits_at_5 / score.target_count,
            "reciprocal_rank": score.reciprocal_rank,
            "candidate_recall_at_50": score.candidate_hits_at_50 / score.target_count,
            "latency_ms": score.latency_ms,
        }

    return {
        "targets": sorted(targets), "chunks": len(rows), "rerank_ms": rerank_ms,
        "hybrid": metrics(original, search_ms),
        "reranked": metrics(rows, search_ms + rerank_ms),
        "evidence": [
            {"chunk_id": str(row.match.chunk_id), **asdict(row.match.location),
             "hybrid_score": row.match.score, "bge_rank": row.rank, **asdict(row.pair)}
            for row in rows
        ],
    }


def pilot(index: int) -> dict[str, object]:
    """Rebuild the original snapshot offline and release scratch storage before BGE."""
    train, test = (cached_split(dataset) for dataset in DATASETS)
    split = partition(train, test)
    manifest = manifest_bytes(split)
    if manifest != MANIFEST.read_bytes():
        raise ValueError("Regenerated split differs from the frozen manifest")
    cases = cases_from_split(train, split)
    if not 1 <= index <= len(cases):
        raise ValueError("Choose a one-based frozen validation position")
    case = cases[index - 1]
    if case.error or not case.targets:
        raise ValueError(case.error or "No eligible targets at this position")
    instance = case.instance
    text = issue_text(train, instance)
    snapshot = cached_snapshot(case)
    verify(case, snapshot)
    print(f"Validation subset | {index} | {instance.instance_id} | {instance.base_commit}", flush=True)
    encoder = JinaEncoder.load(offline=True)
    config = settings("hybrid", encoder, {instance.instance_id: text},
                      sha256(manifest).hexdigest(), fixed=True)
    config["settings"]["cache"] = "Cold scratch indexes and embeddings for one issue"
    candidates: list[Match] = []
    with connect(testing=True) as scratch:
        trial = measure_retrieval(
            scratch, instance, snapshot, text, encoder, root=REPORTS, batch_size=BATCH_SIZE,
            fixed=FixedChunks(encoder.tokenizer), capture=candidates,
            progress=lambda done, total: print(f"Indexed {done}/{total}", flush=True),
        )
    # The two stages need not share scarce laptop VRAM. Exclude both model loads.
    del encoder
    model = Reranker.load(offline=True)
    start = perf_counter()
    rows = compare(text, candidates, model)
    elapsed = (perf_counter() - start) * 1000
    return {
        "position": index, "instance": instance.instance_id, "commit": instance.base_commit,
        "retrieval": config, "dense_query_omitted": trial.query_omitted,
        "reranker": {"model": MODEL, "revision": REVISION, "max_tokens": MAX_TOKENS,
                     "batch_size": 4, "dtype": str(model.model.dtype),
                     "device": str(model.model.device), "truncation": "longest_first"},
        **evaluate({edit.path for edit in case.targets}, rows, trial.search_ms, elapsed),
    }


def main() -> None:
    """Publish a separate local report without updating any completed validation run."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--index", type=int, default=1)
    args = parser.parse_args()
    try:
        report = pilot(args.index)
        target = REPORTS / f"rerank-pilot-{uuid4().hex}.json"
        temp = target.with_suffix(".tmp")
        try:
            temp.write_text(json.dumps(report, indent=2, allow_nan=False), encoding="utf-8")
            temp.replace(target)
        finally:
            temp.unlink(missing_ok=True)
        print(json.dumps({k: v for k, v in report.items()
                          if k not in {"evidence", "retrieval", "reranker"}}, indent=2))
        print(f"Report: {target}")
    except psycopg.Error as error:
        parser.exit(1, f"PostgreSQL pilot failed ({error.sqlstate or type(error).__name__}).\n")
    except (OSError, RuntimeError, ValueError, duckdb.Error) as error:
        parser.exit(1, f"Pilot stopped: {error}\n")


if __name__ == "__main__":
    main()
