"""Sample data for exact CPU recovery, with dropout and a partial accumulation window."""

from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch

from backend.retrieve.reranker import Reranker, ScoredPair
from ml.train.checkpoint import Progress, restore
from ml.train.dataset import Example, Pilot
from ml.train.engine import epoch_order, learning_rate, validation_mrr
from ml.train.fit import fit, verify_history
from ml.train.objective import TrainingConfig
from ml.train.runtime import optimizer_for


class TinyModel(torch.nn.Module):
    """A single learned scale makes dropout and optimizer restoration observable."""

    config = SimpleNamespace(pad_token_id=1)

    def __init__(self) -> None:
        super().__init__()
        self.scale = torch.nn.Parameter(torch.tensor(0.25))
        self.dropout = torch.nn.Dropout(0.25)

    def forward(self, input_ids: torch.Tensor, attention_mask: torch.Tensor) -> SimpleNamespace:
        features = (input_ids * attention_mask).float().sum(dim=1, keepdim=True)
        return SimpleNamespace(logits=self.dropout(features) * self.scale)


def sample_ranker(model: TinyModel) -> Mock:
    """Ranks two windows from one file ahead of a relevant second file."""
    ranker = Mock(spec=Reranker)
    ranker.model = model
    ranker.rank.return_value = [ScoredPair(i, 0.0, 0, 0) for i in (2, 3, 1)]
    return ranker


def issue(target: str) -> SimpleNamespace:
    ranking = SimpleNamespace(
        issue="Sample data", targets=(target,), search_ms=1.0,
        predictions=[SimpleNamespace(path=p) for p in ("fix.py", "other.py", "other.py")],
    )
    return SimpleNamespace(ranking=ranking, passages=("fix.py\na", "other.py\nb", "other.py\nc"))


def test_file_mrr_and_training_mode() -> None:
    ranker = sample_ranker(TinyModel())
    assert validation_mrr(ranker, (issue("fix.py"), issue("miss.py")), bf16=False) == 0.25
    assert ranker.model.training
    ranker.rank.return_value = [ScoredPair(1, 0.0, 0, 0)] * 3
    with pytest.raises(ValueError, match="membership"):
        validation_mrr(ranker, (issue("fix.py"),), bf16=False)
    assert ranker.model.training


def test_warmup_and_decay() -> None:
    config = TrainingConfig()
    plan = config.plan(2076)
    rates = [learning_rate(config, plan, i) for i in range(1, 781)]
    assert rates[0] == pytest.approx(config.learning_rate / 78)
    assert rates[77] == pytest.approx(config.learning_rate)
    assert rates[77] > rates[78] > rates[-1] > 0
    with pytest.raises(ValueError):
        learning_rate(config, plan, 781)


CONFIG = TrainingConfig(accumulation=2, workers=2, pin_memory=False, fused_adamw=False)
IDENTITY = {"bf16": False, "total_steps": 9, "selection": "Sample data"}


def exercise(folder: Path, *, resume: bool = False, limit: int | None = None) -> Progress:
    """Five groups yield three updates per epoch. A tied MRR stops after epoch two."""
    model = TinyModel()
    optimizer = optimizer_for(model, CONFIG)
    pilot = Pilot("sample", "sample", tuple(Example(i, 0, 1.0, ()) for i in range(5)))
    cache = SimpleNamespace(group=lambda i: ((i + 3, 2),) + ((2,),) * 7)
    progress = restore(folder, IDENTITY, model, optimizer) if resume else Progress()
    fit(folder, IDENTITY, progress, CONFIG, sample_ranker(model), optimizer,
        pilot, cache, (issue("fix.py"),), limit)
    return progress


def test_resume_matches_continuous_training(tmp_path: Path) -> None:
    full, split = tmp_path / "full", tmp_path / "split"
    with torch.random.fork_rng(devices=[]):
        torch.default_generator.manual_seed(123)
        continuous = exercise(full)
        torch.default_generator.manual_seed(123)
        paused = exercise(split, limit=2)
        assert paused.step == 2 and not paused.validations
        torch.rand(12)
        resumed = exercise(split, resume=True)

    assert resumed.resumes == [2] and resumed.step == continuous.step == 6
    assert resumed.stopped and resumed.best == {"step": 3, "mrr": 0.5, "issues": 1}
    assert [row["loss"] for row in resumed.updates] == [row["loss"] for row in continuous.updates]
    for epoch in range(2):
        block = resumed.updates[epoch * 3:epoch * 3 + 3]
        assert [i for row in block for i in row["groups"]] == epoch_order(5, CONFIG.seed, epoch)
        assert [len(row["groups"]) for row in block] == [2, 2, 1]
    for filename in ("latest.pt", "best.pt"):
        left = torch.load(full / filename, weights_only=True)
        right = torch.load(split / filename, weights_only=True)
        assert torch.equal(left["model"]["scale"], right["model"]["scale"])
        if filename == "latest.pt":
            for name, value in left["optimizer"]["state"][0].items():
                assert torch.equal(value, right["optimizer"]["state"][0][name])


def test_changed_identity_blocks_resume(tmp_path: Path) -> None:
    exercise(tmp_path, limit=1)
    model = TinyModel()
    with pytest.raises(ValueError, match="changed"):
        restore(tmp_path, {**IDENTITY, "selection": "other"}, model, optimizer_for(model, CONFIG))


def test_inconsistent_history_blocks_resume(tmp_path: Path) -> None:
    progress = exercise(tmp_path, limit=4)
    progress.validations.clear()
    with pytest.raises(ValueError, match="validation checkpoint"):
        verify_history(progress, CONFIG, 5, 9)
    progress.updates[0]["groups"] = [0, 0]
    with pytest.raises(ValueError, match="group order"):
        verify_history(progress, CONFIG, 5, 9)


def test_interrupted_validation_does_not_repeat_updates(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    with monkeypatch.context() as patch:
        patch.setattr("ml.train.fit.validation_mrr", Mock(side_effect=KeyboardInterrupt))
        with pytest.raises(KeyboardInterrupt):
            exercise(tmp_path)
    progress = exercise(tmp_path, resume=True, limit=1)
    assert progress.resumes == [3] and progress.step == 4
    assert progress.validations == [{"step": 3, "mrr": 0.5, "issues": 1}]
