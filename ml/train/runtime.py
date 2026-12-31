"""Shared BGE training primitives. Model construction requires a CUDA device."""

from collections.abc import Sequence

import torch
from transformers import AutoModelForSequenceClassification, PreTrainedModel

from backend.index.embeddings import WEIGHTS
from backend.retrieve.reranker import MAX_TOKENS, MODEL, REVISION
from ml.train.objective import TrainingConfig, group_loss
from ml.train.token_cache import WIDTH


def pad_group(rows: Sequence[Sequence[int]], pad_id: int) -> dict[str, torch.Tensor]:
    """Right-pad one intact group. A literal pad token in source is still real input."""
    if len(rows) != WIDTH or any(not 1 <= len(row) <= MAX_TOKENS for row in rows):
        raise ValueError("Expected one complete group with valid token lengths")
    shape = (WIDTH, max(map(len, rows)))
    ids = torch.full(shape, pad_id, dtype=torch.long)
    mask = torch.zeros(shape, dtype=torch.long)
    for i, row in enumerate(rows):
        ids[i, :len(row)] = torch.tensor(row, dtype=torch.long)
        mask[i, :len(row)] = 1
    return {"input_ids": ids, "attention_mask": mask}


def training_model(config: TrainingConfig) -> PreTrainedModel:
    """Start from local FP32 parameters. Autocast only the forward computation."""
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required for BGE training")
    torch.manual_seed(config.seed)
    torch.set_float32_matmul_precision("high" if config.allow_tf32 else "highest")
    model = AutoModelForSequenceClassification.from_pretrained(
        MODEL, revision=REVISION, cache_dir=WEIGHTS, local_files_only=True,
        trust_remote_code=False, use_safetensors=True, dtype=torch.float32,
    )
    if config.freeze_word_embeddings:
        model.get_input_embeddings().requires_grad_(False)
    if config.gradient_checkpointing:
        # Non-reentrant checkpointing supports frozen inputs to the encoder.
        model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    return model.to("cuda").train()


def optimizer_for(model: torch.nn.Module, config: TrainingConfig) -> torch.optim.AdamW:
    """Exclude frozen parameters from AdamW and its persistent moment buffers."""
    return torch.optim.AdamW(
        (p for p in model.parameters() if p.requires_grad),
        lr=config.learning_rate, weight_decay=config.weight_decay, fused=config.fused_adamw,
    )


def backward_group(
    model: torch.nn.Module, batch: dict[str, torch.Tensor], *,
    weight: float, update_size: int, bf16: bool,
) -> torch.Tensor:
    """Accumulate one contribution and release the graph before the next group."""
    with torch.autocast("cuda", dtype=torch.bfloat16, enabled=bf16):
        logits = model(**batch).logits
    loss = group_loss(logits, weight=weight, update_size=update_size)
    loss.backward()
    return loss.detach()
