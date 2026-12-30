"""Sample data for BGE pooling, truncation and fixed-window controls."""

from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch

from backend.index.embeddings import BGE, BgeEncoder, JinaEncoder
from ml.eval.experiment import fixed_windows


def test_cls_pooling_and_query_only_instruction() -> None:
    tokenizer = Mock(side_effect=[
        {"input_ids": torch.tensor([[101, 1, 102]])},
        {"input_ids": torch.tensor([[101, 2, 3, 102]])},
        {"input_ids": torch.tensor([[101, 4, 102]])},
    ])
    hidden = torch.zeros(2, 4, 384)
    hidden[:, 0, 0] = 2
    hidden[:, -1, 1] = 5
    model = Mock(device=torch.device("cpu"), return_value=SimpleNamespace(last_hidden_state=hidden))
    encoder = BgeEncoder(tokenizer, model)
    passages = encoder.encode_batch(["a", "b c"], "passage")
    assert [call.args[0] for call in tokenizer.call_args_list] == ["a", "b c"]
    assert model.call_args.kwargs["attention_mask"].tolist() == [[1, 1, 1, 0], [1, 1, 1, 1]]
    for item in passages:
        assert item.vector.shape == (384,) and item.vector[0] == 1
    model.return_value = SimpleNamespace(last_hidden_state=hidden[:1, :3])
    encoder.encode("issue", "query")
    tokenizer.assert_called_with(BGE.prompts["query"] + "issue", return_tensors="pt")


def test_overflow_retains_separator_and_records_full_length() -> None:
    tokenizer = Mock(return_value={"input_ids": torch.arange(530).unsqueeze(0)})
    model = Mock(device=torch.device("cpu"))
    model.return_value = SimpleNamespace(last_hidden_state=torch.ones(1, 512, 384))
    result = BgeEncoder(tokenizer, model).encode("long passage", "passage")
    assert (result.total_tokens, result.used_tokens) == (530, 512)
    assert model.call_args.kwargs["input_ids"][0, -2:].tolist() == [510, 529]


def test_bge_uses_cached_jina_tokenizer_for_identical_boundaries(monkeypatch: pytest.MonkeyPatch) -> None:
    tokenizer = Mock(return_value={"offset_mapping": [(i, i + 1) for i in range(600)]})
    load = Mock(return_value=tokenizer)
    monkeypatch.setattr(JinaEncoder, "load_tokenizer", load)
    jina = JinaEncoder(tokenizer, Mock())
    bge = BgeEncoder(Mock(), Mock())
    data = ("example.py", "sha", b"x" * 600)
    assert list(fixed_windows(jina)(*data)) == list(fixed_windows(bge)(*data))
    load.assert_called_once_with(offline=True)
    bge.tokenizer.assert_not_called()
