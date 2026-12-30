"""Exercise cache behavior with deterministic CPU sample data and no downloads."""

from dataclasses import replace
from pathlib import Path
from unittest.mock import Mock

import pytest
import torch

from backend.index import embedding_cache as cache
from backend.index.embeddings import DIMENSION, JINA, MAX_TOKENS, Embedding, Role


def _encode(texts: list[str], role: Role) -> list[Embedding]:
    """Give each sample a recognizable coordinate to expose ordering mistakes."""
    items = []
    for text in texts:
        vector = torch.zeros(DIMENSION)
        vector[ord(text[0])] = 1
        items.append(Embedding(vector, len(text), min(len(text), MAX_TOKENS)))
    return items


@pytest.fixture
def encoder() -> Mock:
    stub = Mock()
    stub.recipe = JINA
    stub.model.dtype = torch.bfloat16
    stub.encode_batch.side_effect = _encode
    return stub


def test_batches_duplicates_partial_hits_and_replay(encoder: Mock, tmp_path: Path) -> None:
    texts = ["c", "a", "c", "b" * 600]
    cold = cache.cached_embeddings(encoder, texts, "passage", batch_size=2, root=tmp_path)
    assert (cold.hits, cold.misses, cold.duplicates, cold.batches) == (0, 3, 1, 2)
    assert [x.vector.argmax().item() for x in cold.items] == [99, 97, 99, 98]
    assert encoder.encode_batch.call_count == 2
    warm = cache.cached_embeddings(encoder, texts, "passage", root=tmp_path)
    assert (warm.hits, warm.misses, warm.batches) == (3, 0, 0)
    assert encoder.encode_batch.call_count == 2
    assert (warm.items[-1].total_tokens, warm.items[-1].used_tokens) == (600, MAX_TOKENS)
    for first, second in zip(cold.items, warm.items, strict=True):
        assert torch.equal(first.vector, second.vector)
    mixed = cache.cached_embeddings(encoder, ["a", "d", "c"], "passage", root=tmp_path)
    assert (mixed.hits, mixed.misses) == (2, 1)
    encoder.encode_batch.assert_called_with(["d"], "passage")


def test_invalidate_settings(encoder: Mock, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    def misses(role: Role = "query") -> int:
        return cache.cached_embeddings(encoder, ["a"], role, root=tmp_path).misses

    assert misses() == 1
    assert misses("passage") == 1
    encoder.model.dtype = torch.float32
    assert misses() == 1
    encoder.recipe = replace(JINA, revision="other")
    assert misses() == 1
    monkeypatch.setitem(encoder.recipe.prompts, "query", "other")
    assert misses() == 1
    monkeypatch.setattr(cache, "MAX_TOKENS", 32)
    assert misses() == 1


def test_corrupt_entry_is_repaired(encoder: Mock, tmp_path: Path) -> None:
    cache.cached_embeddings(encoder, ["a"], "query", root=tmp_path)
    path = next(tmp_path.rglob("*.bin"))
    raw = path.read_bytes()
    path.write_bytes(raw[:-1] + bytes([raw[-1] ^ 1]))
    assert cache.cached_embeddings(encoder, ["a"], "query", root=tmp_path).misses == 1
    assert path.read_bytes() == raw


def test_empty_or_invalid_batch_never_runs_model(encoder: Mock, tmp_path: Path) -> None:
    assert not cache.cached_embeddings(encoder, [], "query", root=tmp_path).items
    with pytest.raises(ValueError, match="positive"):
        cache.cached_embeddings(encoder, ["a"], "query", batch_size=0, root=tmp_path)
    with pytest.raises(ValueError, match="nonempty"):
        cache.cached_embeddings(encoder, ["a", " "], "query", root=tmp_path)
    encoder.encode_batch.assert_not_called()
