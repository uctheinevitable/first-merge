"""Checkpoint retrieval validation, one frozen issue per transaction."""

from collections.abc import Callable
from hashlib import sha256
from importlib.metadata import version
import json

import psycopg
import torch

from backend.index.embeddings import BGE, JINA, MAX_TOKENS, LocalEncoder, Recipe
from backend.index.fixed_chunks import VERSION as FIXED_VERSION
from backend.retrieve.fusion import DEPTH, RRF_K
from database.queries import experiments as sql
from database.queries.evaluation import finish_run, save_result, start_run
from ml.data.history import Case
from ml.eval.baseline import Configuration, configuration
from ml.eval.dense_harness import Method, Trial
from ml.eval.report import report
from ml.eval.rerank_validation import Reranked, before_metrics


BATCH_SIZE = 4


def python_chunker(config: dict[str, object]) -> str:
    """Read the version stored by both the original AST runner and fixed trials."""
    recipe = config.get("settings")
    versions = recipe.get("chunkers") if isinstance(recipe, dict) else None
    if not isinstance(versions, dict) or not isinstance(versions.get(".py"), str):
        raise ValueError("Missing Python chunker version")
    return versions[".py"]


def model_settings(recipe: Recipe) -> dict[str, object]:
    """Run 4 used Jina for both jobs. BGE keeps that exact boundary tokenizer."""
    fields: dict[str, object] = {
        "model": recipe.model, "revision": recipe.revision, "prompts": recipe.prompts,
        "dimensions": recipe.dimensions, "pooling": recipe.pooling,
    }
    if recipe == BGE:
        fields["window_tokenizer"] = {"model": JINA.model, "revision": JINA.revision}
    return fields


def keyword_settings(texts: dict[str, str], digest: str) -> Configuration:
    """Keep the fixed-window CPU baseline distinct from the Step 5 dashboard run."""
    config = configuration(texts, digest)
    config["method"] = "bm25_fixed"
    versions = config["settings"]["chunkers"]
    assert isinstance(versions, dict)
    config["settings"].update({
        "protocol": 2, "chunkers": {**versions, ".py": FIXED_VERSION},
        "window_tokenizer": {"model": JINA.model, "revision": JINA.revision},
        "passage": "path plus code", "depth": DEPTH,
        "queries_sha256": sha256(json.dumps(texts, sort_keys=True).encode()).hexdigest(),
        "packages": {name: version(name) for name in ("transformers", "tokenizers")},
    })
    return config


def settings(
    method: Method, encoder: LocalEncoder, texts: dict[str, str], digest: str,
    *, fixed: bool = False,
) -> Configuration:
    """Pin the retrieval recipe and query bytes without storing issue bodies."""
    if method not in ("dense", "hybrid"):
        raise ValueError("Unknown experiment method")
    if encoder.recipe == BGE and not fixed:
        raise ValueError("BGE validation requires the selected fixed windows")
    config = configuration(texts, digest)
    config["method"] = method
    device = encoder.model.device
    config["hardware"].update({
        "device": str(device), "cuda": torch.version.cuda,
        "gpu": torch.cuda.get_device_name(device) if device.type == "cuda" else None,
    })
    config["settings"].update({
        "protocol": 2, **model_settings(encoder.recipe), "batch_size": BATCH_SIZE,
        "dtype": str(encoder.model.dtype), "token_limit": MAX_TOKENS,
        "passage": "path plus code", "depth": DEPTH, "distance": "cosine",
        "rrf_k": RRF_K if method == "hybrid" else None,
        "timing_scope": "Resident indexes, query encoding, ranking, fusion if hybrid, citations",
        "cache": "per-run passage reuse, fresh Qdrant and scratch schema per issue",
        "queries_sha256": sha256(json.dumps(texts, sort_keys=True).encode()).hexdigest(),
        "packages": {name: version(name) for name in ("torch", "transformers", "qdrant-client", "tokenizers")},
    })
    if fixed:
        # Copy the version map. Mutating it would also change live AST cache keys
        # and invalidate existing validation checkpoints in the same process.
        versions = config["settings"]["chunkers"]
        assert isinstance(versions, dict)
        config["settings"]["chunkers"] = {**versions, ".py": FIXED_VERSION}
    return config


def _record(conn: psycopg.Connection, run: int, case: Case, outcome: Trial | Reranked | None) -> None:
    """An interruption cannot separate a scored result from its resource measurements."""
    targets = tuple(change.path for change in case.targets)
    if outcome is None:
        save_result(conn, run, case.instance, targets=targets, error=case.error)
        return
    extra: dict[str, object] = {}
    if isinstance(outcome, Reranked):
        trial = outcome.retrieval
        final = outcome.final
        elapsed = trial.search_ms + outcome.elapsed_ms
        extra = {"search_ms": trial.search_ms, "rerank_ms": outcome.elapsed_ms,
                 "omissions_by_final_rank": outcome.omissions}
    else:
        trial = outcome
        final = trial.predictions
        elapsed = trial.search_ms
    stats = trial.passages
    with conn.transaction():
        result = save_result(
            conn, run, case.instance, targets=targets, candidates=trial.predictions,
            final=final, latency_ms=elapsed,
        )
        sql.save_measurement(
            conn, result, index_seconds=trial.index_seconds, peak_allocated_bytes=trial.peak_allocated_bytes,
            chunks=stats.chunks, encoded=stats.encoded, truncated=stats.truncated,
            query_omitted=trial.query_omitted, details={
                **extra, "parse_seconds": trial.parse_seconds, "bm25_seconds": trial.bm25_seconds,
                "vector_seconds": trial.vector_seconds, "scratch_bytes": trial.storage_bytes,
                "files": trial.files, "sections": trial.sections, "skipped": trial.skipped,
                "batches": stats.batches, "passage_tokens_omitted": stats.omitted_tokens,
                "query_tokens": trial.query_tokens, "bm25_hits": trial.bm25_hits,
                "dense_hits": trial.dense_hits, "shared": trial.shared,
            },
        )


def execute(
    conn: psycopg.Connection, cases: list[Case], config: Configuration,
    evaluate: Callable[[int, Case], Trial | Reranked], *,
    resume: int | None = None, limit: int | None = None,
) -> dict[str, object]:
    """Limit new outcomes, never the sample size. CLI connections use autocommit."""
    keys = {case.instance.instance_id for case in cases}
    clues = config["settings"].get("clues")
    if (not cases or len(keys) != len(cases) or len(keys) != config["expected_count"]
            or not isinstance(clues, dict) or keys != clues.keys()):
        raise ValueError("Expected one query for every frozen position")
    if limit is not None and limit < 1:
        raise ValueError("Limit must be positive")
    if resume is None:
        run, state = start_run(conn, **config), "running"
    else:
        run = resume
        previous, state = sql.checkpoint(conn, run)
        if previous != config or state not in ("running", "completed"):
            raise ValueError("Incompatible run status, sample, settings or hardware")
    print(f"Run {run} | python -m ml.eval.experiment --resume {run}", flush=True)
    saved = sql.saved_ids(conn, run)
    if not saved <= keys or (state == "completed" and saved != keys):
        raise ValueError("Checkpoint does not match the frozen positions")
    added = 0
    reranking = config["method"].endswith("_reranked")
    for position, case in enumerate(cases, 1):
        key = case.instance.instance_id
        if key in saved:
            continue
        if limit is not None and added >= limit:
            break
        print(f"[{position}/{len(cases)}] {key!r}", flush=True)
        # Keep inference outside the result transaction. Operational failures
        # leave this position pending, while known exclusions are durable.
        trial = evaluate(run, case) if case.targets and not case.error else None
        if trial is not None and isinstance(trial, Reranked) != reranking:
            raise ValueError("Ranking stages do not match experiment settings")
        _record(conn, run, case, trial)
        added += 1
    if state == "running" and len(saved) + added == len(cases):
        finish_run(conn, run)
    summary = report(conn, run, method=config["method"])
    if reranking:
        summary["before_metrics"] = before_metrics(conn, run)
    summary.update({"method": config["method"], "measurements": sql.totals(conn, run),
                    "settings": config["settings"], "hardware": config["hardware"]})
    return summary
