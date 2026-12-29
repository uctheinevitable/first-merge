"""Check the encoder contract on CPU without network access or model weights."""

from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch

from backend.index.embeddings import DIMENSION, MAX_TOKENS, JinaEncoder, Role


@pytest.fixture
def encoder() -> JinaEncoder:
    """Sample data with a distinct last token to detect incorrect pooling."""
    tokenizer = Mock(return_value={"input_ids": torch.tensor([[1, 2]])})
    hidden = torch.zeros(1, 2, DIMENSION, dtype=torch.bfloat16)
    hidden[0, 0, 2] = 1
    hidden[0, 1, :2] = torch.tensor([3, 4])
    model = Mock(device=torch.device("cpu"), return_value=SimpleNamespace(last_hidden_state=hidden))
    return JinaEncoder(tokenizer, model)


@pytest.mark.parametrize(("role", "prefix"), [
    ("query", "Find the most relevant code snippet given the following query:\n"),
    ("passage", "Candidate code snippet:\n"),
])
def test_prompt_and_pooling(encoder: JinaEncoder, role: Role, prefix: str) -> None:
    result = encoder.encode("    return x", role)
    encoder.tokenizer.assert_called_once_with(prefix + "    return x", return_tensors="pt")
    expected = torch.zeros(896)
    expected[:2] = torch.tensor([0.6, 0.8])
    torch.testing.assert_close(result.vector, expected)
    assert result.used_tokens == result.total_tokens == 2


def test_limit_keeps_prefix_and_reports_original_size(encoder: JinaEncoder) -> None:
    ids = torch.arange(MAX_TOKENS + 3).unsqueeze(0)
    encoder.tokenizer.return_value = {"input_ids": ids}
    encoder.model.return_value.last_hidden_state = torch.ones(1, MAX_TOKENS, DIMENSION)
    result = encoder.encode("long issue", "query")
    assert (result.used_tokens, result.total_tokens) == (MAX_TOKENS, MAX_TOKENS + 3)
    torch.testing.assert_close(encoder.model.call_args.kwargs["input_ids"], ids[:, :-3])


def test_pool_before_padding_and_keep_real_zero_tokens(encoder: JinaEncoder) -> None:
    encoder.tokenizer.side_effect = [
        {"input_ids": torch.tensor([[0]])}, {"input_ids": torch.tensor([[2, 3]])},
    ]
    hidden = torch.zeros(2, 2, DIMENSION)
    hidden[0, 0, 4] = 1
    hidden[1, 1, 7] = 1
    encoder.model.return_value.last_hidden_state = hidden
    short, long = encoder.encode_batch(["a", "b c"], "passage")
    assert encoder.model.call_count == 1
    assert encoder.model.call_args.kwargs["attention_mask"].tolist() == [[1, 0], [1, 1]]
    assert short.vector[4] == long.vector[7] == 1
    assert (short.used_tokens, long.used_tokens) == (1, 2)


def test_blank_input_skips_inference(encoder: JinaEncoder) -> None:
    with pytest.raises(ValueError, match="nonempty"):
        encoder.encode("  \n", "passage")
    encoder.model.assert_not_called()


@pytest.mark.parametrize("value", [0.0, float("nan"), float("inf")])
def test_reject_invalid_vectors(encoder: JinaEncoder, value: float) -> None:
    encoder.model.return_value.last_hidden_state.fill_(value)
    with pytest.raises(ValueError, match="norm"):
        encoder.encode("issue", "query")
