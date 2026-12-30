"""Run, pause or resume an offline validation experiment by explicit run ID."""

import argparse
from hashlib import sha256
import json
from typing import Literal, cast
from uuid import uuid4

import duckdb
import psycopg

from backend.index.embeddings import BGE, JINA, BgeEncoder, JinaEncoder, LocalEncoder
from backend.index.fixed_chunks import FixedChunks, VERSION as FIXED_VERSION
from backend.ingest.github import GitHubError
from backend.retrieve.bm25 import Match
from backend.retrieve.reranker import Reranker
from database.connection import connect
from database.queries import experiments as sql
from ml.data.benchmarks import CACHE, DATASETS, cached_split
from ml.data.history import Case, cases_from_split, verify
from ml.data.split import MANIFEST, manifest_bytes, partition
from ml.eval.checkpoints import BATCH_SIZE, execute, keyword_settings, python_chunker, settings
from ml.eval.dense_harness import Method, Trial, measure_keywords, measure_retrieval
from ml.eval.harness import issue_text
from ml.eval.pilot import REPORTS
from ml.eval.rerank_validation import Reranked, rerank, with_reranker
from ml.eval.verify import cached_snapshot


type ExperimentMethod = Method | Literal["bm25_fixed", "dense_reranked", "hybrid_reranked"]


def fixed_windows(encoder: LocalEncoder) -> FixedChunks:
    """Keep the original Jina boundaries even when BGE encodes each passage."""
    tokenizer = encoder.tokenizer if encoder.recipe == JINA else JinaEncoder.load_tokenizer(offline=True)
    return FixedChunks(tokenizer)


def _saved_model(config: dict[str, object]) -> str:
    if config["method"] == "bm25_fixed":
        return "tokenizer only"
    recipe = config["settings"]
    if isinstance(recipe, dict):
        if recipe.get("model") == JINA.model:
            return "jina"
        if recipe.get("model") == BGE.model:
            return "bge"
    raise ValueError("Unknown saved embedding model")


def run_experiment(
    conn: psycopg.Connection, method: ExperimentMethod, resume: int | None, limit: int | None,
    *, fixed: bool = True, model: str = "jina",
) -> dict[str, object]:
    """Regenerate the overlap-safe split and reuse local models across issues."""
    reranking = method.endswith("_reranked")
    if reranking and (not fixed or model != "jina"):
        raise ValueError("Reranking uses fixed windows and Jina retrieval.")
    classifier = None
    train, test = (cached_split(dataset) for dataset in DATASETS)
    split = partition(train, test)
    manifest = manifest_bytes(split)
    if MANIFEST.read_bytes() != manifest:
        raise ValueError("Regenerated split differs from the frozen manifest")
    cases = cases_from_split(train, split)
    texts = {c.instance.instance_id: issue_text(train, c.instance) for c in cases}
    digest = sha256(manifest).hexdigest()
    if method == "bm25_fixed":
        encoder = None
        windows = FixedChunks(JinaEncoder.load_tokenizer(offline=True))
        config = keyword_settings(texts, digest)
    else:
        encoder = (BgeEncoder if model == "bge" else JinaEncoder).load(offline=True)
        retrieval = cast(Method, method.removesuffix("_reranked"))
        config = settings(retrieval, encoder, texts, digest, fixed=fixed)
        windows = fixed_windows(encoder) if fixed else None
        if reranking:
            classifier = Reranker.load(offline=True)
            config = with_reranker(config, classifier)

    def evaluate(run: int, case: Case) -> Trial | Reranked:
        snapshot = cached_snapshot(case)
        verify(case, snapshot)
        row = case.instance
        # Keep original issue text as the only query. Each new trial starts
        # with its own embedding cache, including when the method is repeated.
        with connect(testing=True) as scratch:
            if method == "bm25_fixed":
                assert windows is not None
                return measure_keywords(scratch, row, snapshot, texts[row.instance_id],
                                        root=REPORTS, fixed=windows)
            assert encoder is not None
            candidates: list[Match] = []
            trial = measure_retrieval(
                scratch, row, snapshot, texts[row.instance_id], encoder, method=retrieval,
                root=REPORTS, batch_size=BATCH_SIZE, fixed=windows,
                capture=candidates if classifier is not None else None,
                embedding_root=CACHE.parent / "experiments" / str(run) / "embeddings",
            )
        # Release the scratch schema and vector store before scoring pairs.
        if classifier is None:
            return trial
        return rerank(trial, texts[row.instance_id], candidates, classifier)

    return execute(conn, cases, config, evaluate, resume=resume, limit=limit)


def _export(summary: dict[str, object]) -> None:
    """Database checkpoints remain authoritative if exporting is interrupted."""
    REPORTS.mkdir(parents=True, exist_ok=True)
    target = REPORTS / f"experiment-{summary['run_id']}.json"
    temp = target.with_suffix(f".{uuid4().hex}.tmp")
    try:
        temp.write_text(json.dumps(summary, indent=2, allow_nan=False) + "\n", encoding="utf-8")
        temp.replace(target)
    finally:
        temp.unlink(missing_ok=True)
    fields = ("run_id", "method", "status", "coverage", "before_metrics",
              "scored_metrics", "measurements")
    print(json.dumps({key: summary[key] for key in fields if key in summary}, indent=2))
    print(f"Report: {target}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    actions = parser.add_mutually_exclusive_group(required=True)
    actions.add_argument("--start", choices=("dense", "hybrid", "bm25_fixed",
                                            "hybrid_reranked", "dense_reranked"))
    actions.add_argument("--resume", type=int, metavar="RUN_ID")
    actions.add_argument("--status", action="store_true")
    parser.add_argument("--limit", type=int, help="Stop after this many newly saved positions")
    parser.add_argument("--chunking", choices=("ast", "fixed"), help="New runs only. Default: fixed")
    parser.add_argument("--model", choices=("jina", "bge"), help="New runs only. Default: jina")
    args = parser.parse_args()
    if args.start == "bm25_fixed" and (args.model or args.chunking == "ast"):
        parser.error("bm25_fixed uses the fixed boundary tokenizer without an embedding model.")
    if (args.chunking or args.model) and not args.start:
        parser.error("Use --model and --chunking only with --start. Resume uses the saved settings.")
    if args.model == "bge" and args.chunking == "ast":
        parser.error("Compare BGE with run 4 using fixed windows.")
    if args.limit is not None and (args.limit < 1 or args.status):
        parser.error("Use a positive --limit with --start or --resume")
    try:
        with connect() as conn:
            conn.autocommit = True
            if not conn.execute("SELECT to_regclass('retrieval_measurements')").fetchone()[0]:
                raise ValueError("Apply migration 004 with python -m database.migrate")
            if args.status:
                runs = sql.status(conn)
                if not runs:
                    print("No retrieval experiments.")
                for run, method, state, saved, expected in runs:
                    config, _ = sql.checkpoint(conn, run)
                    print(f"Run {run} | {method} | {_saved_model(config)} | {python_chunker(config)} "
                          f"| {state} | {saved}/{expected} saved")
                return
            # One session owns the scratch schema. Closing the connection releases
            # this session-level lock even on Ctrl+C or a failed CUDA operation.
            if not conn.execute("SELECT pg_try_advisory_lock(674001)").fetchone()[0]:
                raise ValueError("Another retrieval experiment is running")
            method = args.start
            fixed = args.chunking != "ast"
            model = args.model or "jina"
            if args.resume is not None:
                previous, _ = sql.checkpoint(conn, args.resume)
                method = previous["method"]
                fixed = python_chunker(previous) == FIXED_VERSION
                model = _saved_model(previous)
            _export(run_experiment(conn, cast(ExperimentMethod, method), args.resume, args.limit,
                                   fixed=fixed, model=model))
    except KeyboardInterrupt:
        parser.exit(130, "Interrupted. Check saved progress with python -m ml.eval.experiment --status\n")
    except psycopg.Error as error:
        parser.exit(1, f"Database error ({error.sqlstate or type(error).__name__}). Check --status.\n")
    except (OSError, ValueError, RuntimeError, GitHubError, duckdb.Error) as error:
        parser.exit(1, f"Stopped: {error}. Check --status before resuming.\n")


if __name__ == "__main__":
    main()
