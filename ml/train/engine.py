"""Deterministic group order, bounded CPU preparation and validation for one BGE model."""

from collections.abc import Iterable, Iterator
from concurrent.futures import ThreadPoolExecutor
from math import isfinite
from random import Random
from statistics import fmean
from time import perf_counter

import torch

from backend.retrieve.reranker import Reranker
from ml.eval.metrics import score_issue
from ml.train.dataset import Pilot
from ml.train.objective import TrainingConfig
from ml.train.runtime import backward_group, pad_group
from ml.train.token_cache import TokenCache
from ml.train.validation_cache import ValidationIssue


type Batch = tuple[int, dict[str, torch.Tensor]]


def epoch_order(size: int, seed: int, epoch: int) -> list[int]:
    """Regenerate the same permutation on resume without touching dropout randomness."""
    order = list(range(size))
    Random(seed + epoch).shuffle(order)
    return order


def learning_rate(config: TrainingConfig, plan: dict[str, int], step: int) -> float:
    """Use one-based steps, warm up linearly, then decay to zero after the last step."""
    warmup, total = plan["warmup_updates"], plan["max_updates"]
    if not 1 <= step <= total:
        raise ValueError("Step outside the training schedule")
    if step <= warmup:
        return config.learning_rate * step / warmup
    peak_step = max(1, warmup)
    return config.learning_rate * (total - step + 1) / (total - peak_step + 1)


def batches(
    cache: TokenCache, indices: Iterable[int], pad_id: int, config: TrainingConfig,
) -> Iterator[Batch]:
    """Share a read-only mapping across threads and preserve submission order.

    Bounded prefetch avoids copying the whole pilot into Windows worker processes.
    Only the main thread runs the model.
    """
    def prepare(index: int) -> Batch:
        host = pad_group(cache.group(index), pad_id)
        if config.pin_memory:
            host = {key: tensor.pin_memory() for key, tensor in host.items()}
        return index, host

    if config.workers == 0:
        yield from map(prepare, indices)
    else:
        with ThreadPoolExecutor(max_workers=config.workers) as pool:
            yield from pool.map(prepare, indices, buffersize=2 * config.workers)


def update(
    model: torch.nn.Module, optimizer: torch.optim.Optimizer, pilot: Pilot,
    stream: Iterator[Batch], size: int, *, step: int, lr: float, bf16: bool,
) -> dict:
    """Consume exactly one accumulation window and time through the optimizer step."""
    device = next(model.parameters()).device
    cuda = device.type == "cuda"
    for group in optimizer.param_groups:
        group["lr"] = lr
    optimizer.zero_grad(set_to_none=True)
    if cuda:
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
    start = perf_counter()
    loss = 0.0
    indices = []
    for _ in range(size):
        index, host = next(stream)
        indices.append(index)
        batch = {k: v.to(device, non_blocking=cuda) for k, v in host.items()}
        loss += backward_group(
            model, batch, weight=pilot.groups[index].weight, update_size=size, bf16=bf16,
        ).item()
    if not isfinite(loss):
        raise ValueError("Non-finite accumulated loss")
    # Reject invalid gradients before they can contaminate AdamW's moving averages.
    torch.nn.utils.get_total_norm(
        [p.grad for p in model.parameters() if p.grad is not None], error_if_nonfinite=True,
    )
    optimizer.step()
    if cuda:
        torch.cuda.synchronize()
    elapsed = perf_counter() - start
    return {
        "step": step, "groups": indices, "loss": loss, "learning_rate": lr,
        "groups_per_second": size / elapsed,
        "peak_reserved_bytes": torch.cuda.max_memory_reserved() if cuda else None,
        "peak_allocated_bytes": torch.cuda.max_memory_allocated() if cuda else None,
    }


@torch.inference_mode()
def validation_mrr(
    ranker: Reranker, issues: tuple[ValidationIssue, ...], *, bf16: bool,
) -> float:
    """Score every frozen issue by first relevant distinct file. Misses contribute zero."""
    if not issues:
        raise ValueError("No validation issues")
    previous = ranker.model.training
    ranker.model.eval()
    values = []
    try:
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=bf16):
            for item in issues:
                row = item.ranking
                paths = [p.path for p in row.predictions]
                ordered = ranker.rank(row.issue, item.passages)
                ranks = [pair.input_rank for pair in ordered]
                if sorted(ranks) != list(range(1, len(paths) + 1)):
                    raise ValueError("Validation reranking changed candidate membership")
                score = score_issue(
                    row.targets, [paths[i - 1] for i in ranks],
                    candidate_chunks=paths, latency_ms=row.search_ms,
                )
                if score is None:
                    raise ValueError("Unexpected unscored validation issue")
                values.append(score.reciprocal_rank)
    finally:
        ranker.model.train(previous)
    return fmean(values)
