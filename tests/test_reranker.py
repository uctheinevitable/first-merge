"""Exercise the cross-encoder contract with sample data and no cached weights."""

from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch

from backend.retrieve import reranker


def sample_batch(size: int) -> Mock:
    """Sample data with two retained issue tokens and one retained code token."""
    batch = Mock()
    batch.to.return_value = {"input_ids": torch.zeros(size, 8, dtype=torch.long)}
    batch.sequence_ids.return_value = [None, 0, 0, None, None, 1, None, None]
    return batch


def test_batch_order_ties_and_truncation() -> None:
    tokenizer = Mock(side_effect=[
        {"input_ids": [1, 2, 3]}, sample_batch(2), {"input_ids": [4, 5]}, {"input_ids": [6]},
        sample_batch(1), {"input_ids": [7, 8, 9]},
    ])
    model = Mock(device=torch.device("cpu"), side_effect=[
        SimpleNamespace(logits=torch.tensor([[-2.0], [1.0]])),
        SimpleNamespace(logits=torch.tensor([[1.0]])),
    ])
    results = reranker.Reranker(tokenizer, model).rank(
        "sort the list", ["first item", "second", "third item here"], batch_size=2,
    )
    assert results == [
        reranker.ScoredPair(2, 1.0, 1, 0),
        reranker.ScoredPair(3, 1.0, 1, 2),
        reranker.ScoredPair(1, -2.0, 1, 1),
    ]
    assert model.call_count == 2
    args = tokenizer.call_args_list[1]
    assert args.args == (["sort the list"] * 2, ["first item", "second"])
    assert args.kwargs["max_length"] == 512 and args.kwargs["truncation"] == "longest_first"


def test_empty_or_invalid_inputs_skip_inference() -> None:
    model = Mock()
    ranker = reranker.Reranker(Mock(), model)
    assert ranker.rank("issue", []) == []
    for issue, code, size in [(" ", ["x"], 1), ("issue", [" "], 1), ("issue", ["x"], 0)]:
        with pytest.raises(ValueError):
            ranker.rank(issue, code, batch_size=size)
    model.assert_not_called()


@pytest.mark.parametrize("scores", [[[float("nan")]], [[float("inf")]], [[1.0, 2.0]]])
def test_invalid_scores(scores: list[list[float]]) -> None:
    tokenizer = Mock(side_effect=[{"input_ids": [1]}, sample_batch(1)])
    model = Mock(device=torch.device("cpu"), return_value=SimpleNamespace(logits=torch.tensor(scores)))
    with pytest.raises(ValueError, match="logit"):
        reranker.Reranker(tokenizer, model).rank("issue", ["code"])


def test_cached_by_default(monkeypatch: pytest.MonkeyPatch) -> None:
    tokenizer, classifier = Mock(), Mock()
    monkeypatch.setattr(reranker.AutoTokenizer, "from_pretrained", tokenizer)
    monkeypatch.setattr(reranker.AutoModelForSequenceClassification, "from_pretrained", classifier)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    reranker.Reranker.load()
    for loader in (tokenizer, classifier):
        assert loader.call_args.args == ("BAAI/bge-reranker-base",)
        assert loader.call_args.kwargs["revision"] == reranker.REVISION
        assert loader.call_args.kwargs["local_files_only"] is True
        assert loader.call_args.kwargs["trust_remote_code"] is False
    assert classifier.call_args.kwargs["use_safetensors"] is True
