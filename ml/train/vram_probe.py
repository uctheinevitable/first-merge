"""Measure two disposable AdamW updates on the largest padded training group."""

from dataclasses import asdict, replace
import gc
import json
from math import isfinite
from tempfile import NamedTemporaryFile
from pathlib import Path
from time import perf_counter

import duckdb
import torch

from backend.retrieve.reranker import MODEL, REVISION
from ml.data.training_store import ROOT
from ml.train.dataset import load_pilot
from ml.train.objective import TrainingConfig
from ml.train.runtime import backward_group, optimizer_for, pad_group, training_model
from ml.train.token_cache import WIDTH, Slot, open_cache


REPORT = ROOT.parent / "vram-probe.json"
# Decimal GB, measured against PyTorch's high-water mark including cached blocks.
LIMIT_BYTES = 5_300_000_000


def longest_group(slots: tuple[Slot, ...]) -> int:
    """Maximize padded width, then real tokens. Keep the earliest exact tie."""
    if not slots or len(slots) % WIDTH:
        raise ValueError("Expected complete token groups")

    def size(index: int) -> tuple[int, int]:
        lengths = [s.length for s in slots[index * WIDTH:(index + 1) * WIDTH]]
        return max(lengths), sum(lengths)

    return max(range(len(slots) // WIDTH), key=size)


def _measure(
    rows: tuple[tuple[int, ...], ...], weight: float, config: TrainingConfig, result: dict,
) -> None:
    """Keep both peaks. The second forward overlaps with initialized AdamW state."""
    result["stage"] = "model"
    model = training_model(config)
    if model.config.pad_token_id is None:
        raise ValueError("BGE requires a padding token")
    optimizer = optimizer_for(model, config)
    bf16 = config.prefer_bf16 and torch.cuda.is_bf16_supported()
    result["precision"] = "bf16 autocast" if bf16 else "fp32"
    result["trainable_parameters"] = sum(p.numel() for p in model.parameters() if p.requires_grad)
    result["frozen_parameters"] = sum(p.numel() for p in model.parameters() if not p.requires_grad)
    host = pad_group(rows, model.config.pad_token_id)
    if config.pin_memory:
        host = {key: tensor.pin_memory() for key, tensor in host.items()}

    for step in (1, 2):
        optimizer.zero_grad(set_to_none=True)
        torch.cuda.synchronize()
        start = perf_counter()
        total = 0.0
        for i in range(config.accumulation):
            result["stage"] = f"update {step}, group {i + 1}, forward/backward"
            batch = {key: value.to("cuda", non_blocking=config.pin_memory)
                     for key, value in host.items()}
            loss = backward_group(
                model, batch, weight=weight, update_size=config.accumulation, bf16=bf16,
            )
            total += loss.item()
            del batch, loss
        result["stage"] = f"update {step}, AdamW"
        optimizer.step()
        torch.cuda.synchronize()
        elapsed = perf_counter() - start
        if not optimizer.state or not isfinite(total):
            raise RuntimeError("Missing AdamW state or invalid loss")
        result["updates"].append({
            "step": step, "weighted_loss": total, "seconds": elapsed,
            "groups_per_second": config.accumulation / elapsed,
            "peak_allocated_bytes": torch.cuda.max_memory_allocated(),
            "peak_reserved_bytes": torch.cuda.max_memory_reserved(),
        })
    result["stage"] = "complete"


def attempt(
    rows: tuple[tuple[int, ...], ...], weight: float, config: TrainingConfig,
) -> dict:
    """Only CUDA allocation failures trigger a memory retry. Surface unrelated errors."""
    gc.collect()
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    result = {"config": asdict(config), "updates": [], "free_before_bytes": torch.cuda.mem_get_info()[0]}
    try:
        _measure(rows, weight, config, result)
    except torch.cuda.OutOfMemoryError:
        result["status"] = "cuda_oom"
    else:
        result["status"] = "fits" if torch.cuda.max_memory_reserved() < LIMIT_BYTES else "over_budget"
    result["peak_allocated_bytes"] = torch.cuda.max_memory_allocated()
    result["peak_reserved_bytes"] = torch.cuda.max_memory_reserved()
    return result


def probe() -> dict:
    """Try checkpointing once if needed. Never change cached lengths or group width."""
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA unavailable. No CPU fallback for the VRAM probe.")
    pilot = load_pilot()
    with open_cache(pilot) as cache:
        index = longest_group(cache.slots)
        rows = cache.group(index)
        cache_name = cache.path.name
    example = pilot.groups[index]
    config = TrainingConfig()
    results = []
    for checkpointing in (False, True):
        setting = replace(config, gradient_checkpointing=checkpointing)
        results.append(attempt(rows, example.weight, setting))
        if results[-1]["status"] == "fits":
            break
    return {
        "model": MODEL, "revision": REVISION, "torch": str(torch.__version__),
        "cuda": torch.version.cuda, "gpu": torch.cuda.get_device_name(),
        "device_bytes": torch.cuda.get_device_properties(0).total_memory,
        "limit_bytes": LIMIT_BYTES, "dataset_sha256": pilot.dataset_sha256,
        "selection_sha256": pilot.selection_sha256, "cache": cache_name,
        "group_index": index, "position": example.position,
        "positive_index": example.positive_index, "weight": example.weight,
        "lengths": list(map(len, rows)), "attempts": results,
        "fits": results[-1]["status"] == "fits",
    }


def save_report(report: dict) -> None:
    """Publish the latest completed probe, including unsuccessful memory attempts."""
    REPORT.parent.mkdir(parents=True, exist_ok=True)
    stream = NamedTemporaryFile(dir=REPORT.parent, delete=False)
    temp = Path(stream.name)
    try:
        with stream:
            stream.write(json.dumps(report, indent=2, allow_nan=False).encode())
        temp.replace(REPORT)
    finally:
        temp.unlink(missing_ok=True)


if __name__ == "__main__":
    try:
        report = probe()
        save_report(report)
        print(json.dumps(report, indent=2))
        print(f"Report: {REPORT}")
        if not report["fits"]:
            raise SystemExit("Neither setting met the VRAM budget. Review before shortening inputs.")
    except (OSError, ValueError, KeyError, TypeError, RuntimeError, duckdb.Error) as error:
        raise SystemExit(f"VRAM probe stopped: {error}") from error
