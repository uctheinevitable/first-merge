"""Rerank frozen validation candidates and reconstruct the paired retrieval baseline."""

from dataclasses import asdict, dataclass, replace
from time import perf_counter

import psycopg
import torch

from backend.retrieve.bm25 import Match
from backend.retrieve.fusion import DEPTH
from backend.retrieve.reranker import MAX_TOKENS, MODEL, REVISION, Reranker
from database.queries.evaluation import Prediction
from ml.eval.baseline import Configuration
from ml.eval.dense_harness import Trial
from ml.eval.metrics import score_issue, summarize
from ml.eval.rerank_issue import compare


@dataclass(frozen=True)
class Reranked:
    """Keep both orders and per-pair truncation without retaining source text."""

    retrieval: Trial
    final: tuple[Prediction, ...]
    elapsed_ms: float
    omissions: list[dict[str, int]]


def with_reranker(config: Configuration, model: Reranker) -> Configuration:
    """Separate checkpoints from the original retrievers and pin inference settings."""
    if config["method"] not in ("dense", "hybrid"):
        raise ValueError("BGE requires dense or hybrid candidates")
    return {
        **config, "method": f"{config['method']}_reranked",
        "settings": {
            **config["settings"], "protocol": 3,
            "reranker": {"model": MODEL, "revision": REVISION, "max_tokens": MAX_TOKENS,
                         "batch_size": 4, "truncation": "longest_first",
                         "dtype": str(model.model.dtype), "device": str(model.model.device)},
            "timing_scope": "Resident-index search and citations plus BGE pair scoring and sorting",
        },
    }


def rerank(trial: Trial, text: str, candidates: list[Match], model: Reranker) -> Reranked:
    """Only issue text and the retrieved path/code pairs reach the cross-encoder."""
    if not 1 <= len(candidates) <= DEPTH or tuple(
        (m.chunk_id, m.location.path, m.location.start_line, m.location.end_line)
        for m in candidates
    ) != tuple((p.chunk_id, p.path, p.start_line, p.end_line) for p in trial.predictions):
        raise ValueError("Captured shortlist differs from retrieval citations")
    start = perf_counter()
    rows = compare(text, candidates, model)
    elapsed = (perf_counter() - start) * 1000
    # measure_retrieval resets the CUDA peak before indexing. Include the
    # reranking stage in that same peak, after logits have reached the CPU.
    device = model.model.device
    if device.type == "cuda":
        trial = replace(trial, peak_allocated_bytes=torch.cuda.max_memory_allocated(device))
    final = tuple(replace(trial.predictions[row.pair.input_rank - 1], score=row.pair.logit)
                  for row in rows)
    omissions = [{"input_rank": row.pair.input_rank, "issue": row.pair.issue_omitted,
                  "code": row.pair.code_omitted} for row in rows]
    return Reranked(trial, final, elapsed, omissions)


def before_metrics(conn: psycopg.Connection, run: int) -> dict[str, object]:
    """Include previously committed positions on resume, using the original search time."""
    rows = conn.execute("""
        SELECT r.target_paths, (m.details->>'search_ms')::double precision,
               ARRAY(SELECT p.path FROM retrieval_predictions p
                     WHERE p.result_id = r.id AND p.stage = 'candidate' ORDER BY p.position)
        FROM evaluation_results r JOIN retrieval_measurements m ON m.result_id = r.id
        WHERE r.run_id = %s AND r.outcome = 'scored' ORDER BY r.instance_id
    """, (run,)).fetchall()
    scores = []
    for targets, elapsed, paths in rows:
        if not paths or elapsed is None:
            raise ValueError("Missing pre-reranking evidence")
        scores.append(score_issue(targets, paths, candidate_chunks=paths, latency_ms=elapsed))
    return asdict(summarize(scores))
