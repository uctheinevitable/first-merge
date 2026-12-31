"""Sample data for the probe. Exercise control flow without CUDA or model downloads."""

from contextlib import nullcontext
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch

from ml.train import runtime, vram_probe as probe
from ml.train.objective import TrainingConfig
from ml.train.token_cache import Slot


def test_longest_group_is_selected_by_padded_cost() -> None:
    lengths = [500] * 8 + [512] + [2] * 7 + [512] * 16
    slots = tuple(Slot(0, length, 0, 0) for length in lengths)
    assert probe.longest_group(slots) == 2
    with pytest.raises(ValueError):
        probe.longest_group(slots[:-1])


def test_mask_uses_lengths_even_for_literal_pad_tokens() -> None:
    rows = [(0, 1, 2)] + [(0, 2)] * 7
    batch = runtime.pad_group(rows, 1)
    assert batch["input_ids"].shape == (8, 3)
    assert batch["input_ids"][1].tolist() == [0, 2, 1]
    assert batch["attention_mask"].tolist() == [[1, 1, 1]] + [[1, 1, 0]] * 7
    with pytest.raises(ValueError):
        runtime.pad_group(rows[:-1], 1)


def test_no_cuda_stops_before_loading_data(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    with pytest.raises(RuntimeError, match="CUDA unavailable"):
        probe.probe()


def test_local_frozen_embeddings_and_checkpointing(monkeypatch: pytest.MonkeyPatch) -> None:
    model = Mock()
    model.to.return_value = model
    model.train.return_value = model
    loader = Mock(return_value=model)
    monkeypatch.setattr(runtime.AutoModelForSequenceClassification, "from_pretrained", loader)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch, "manual_seed", Mock())
    monkeypatch.setattr(torch, "set_float32_matmul_precision", Mock())
    runtime.training_model(TrainingConfig(gradient_checkpointing=True))
    assert loader.call_args.kwargs["local_files_only"] is True
    assert loader.call_args.kwargs["dtype"] == torch.float32
    model.get_input_embeddings.return_value.requires_grad_.assert_called_once_with(False)
    model.gradient_checkpointing_enable.assert_called_once_with(
        gradient_checkpointing_kwargs={"use_reentrant": False},
    )
    model.train.assert_called_once_with()


@pytest.mark.parametrize("first,expected", [
    (probe.LIMIT_BYTES - 1, ["fits"]),
    (probe.LIMIT_BYTES, ["over_budget", "fits"]),
    (None, ["cuda_oom", "fits"]),
])
def test_retry_policy(
    first: int | None, expected: list[str], monkeypatch: pytest.MonkeyPatch,
) -> None:
    pilot = SimpleNamespace(groups=[SimpleNamespace(weight=2.0, position=3, positive_index=0)],
                            dataset_sha256="sample", selection_sha256="sample")
    cache = SimpleNamespace(slots=(Slot(0, 2, 0, 0),) * 8, group=lambda i: ((0, 2),) * 8,
                            path=SimpleNamespace(name="sample.bin"))
    monkeypatch.setattr(probe, "load_pilot", lambda: pilot)
    monkeypatch.setattr(probe, "open_cache", lambda p: nullcontext(cache))
    reserved = 0

    def measure(rows: tuple, weight: float, config: TrainingConfig, result: dict) -> None:
        nonlocal reserved
        assert weight == 2.0 and len(rows) == 8
        if not config.gradient_checkpointing and first is None:
            raise torch.cuda.OutOfMemoryError("Sample data")
        reserved = 10 if config.gradient_checkpointing else first

    monkeypatch.setattr(probe, "_measure", measure)
    for name, value in {
        "is_available": True, "empty_cache": None, "reset_peak_memory_stats": None,
        "max_memory_allocated": 1, "mem_get_info": (100, 200), "get_device_name": "Sample data",
        "get_device_properties": SimpleNamespace(total_memory=200),
    }.items():
        monkeypatch.setattr(torch.cuda, name, Mock(return_value=value))
    monkeypatch.setattr(torch.cuda, "max_memory_reserved", lambda: reserved)
    report = probe.probe()
    assert [a["status"] for a in report["attempts"]] == expected
    assert report["fits"]
    assert report["attempts"][-1]["config"]["gradient_checkpointing"] == (len(expected) == 2)


def test_second_update_reuses_optimizer_state(monkeypatch: pytest.MonkeyPatch) -> None:
    """Use a tiny CPU classifier and redirect only the probe's batch transfer."""
    class Classifier(torch.nn.Module):
        config = SimpleNamespace(pad_token_id=1)

        def __init__(self) -> None:
            super().__init__()
            self.scale = torch.nn.Parameter(torch.tensor(0.0))

        def forward(self, input_ids: torch.Tensor, attention_mask: torch.Tensor) -> SimpleNamespace:
            return SimpleNamespace(logits=input_ids[:, :1].float() * self.scale)

    model = Classifier()
    config = TrainingConfig(pin_memory=False, prefer_bf16=False, fused_adamw=False)
    optimizer = runtime.optimizer_for(model, config)
    monkeypatch.setattr(probe, "training_model", lambda c: model)
    monkeypatch.setattr(probe, "optimizer_for", lambda m, c: optimizer)
    rows = ((3, 2),) + ((0, 2),) * 7
    host = {key: Mock(to=Mock(return_value=value))
            for key, value in runtime.pad_group(rows, 1).items()}
    monkeypatch.setattr(probe, "pad_group", lambda r, p: host)
    for name in ("synchronize", "max_memory_allocated", "max_memory_reserved"):
        monkeypatch.setattr(torch.cuda, name, Mock(return_value=0))
    result = {"updates": []}
    probe._measure(rows, 1.0, config, result)
    assert host["input_ids"].to.call_count == 16
    assert [row["step"] for row in result["updates"]] == [1, 2]
    assert optimizer.state[model.scale]["step"].item() == 2
    assert model.scale.item() > 0
