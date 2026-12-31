"""Sample data for token cache tests. No weights, network or CUDA required."""

from dataclasses import replace
from pathlib import Path
from unittest.mock import Mock

import pytest

from ml.train import token_cache as tokens
from ml.train.dataset import Example, Pilot


def sample() -> Pilot:
    """Two positives share the same seven competitors in BM25 order."""
    groups = tuple(
        Example(2, i, 1.0, tuple(("issue", str(n)) for n in (p, *range(1, 8))))
        for i, p in enumerate((8, 9))
    )
    return Pilot("sample-data", "sample-selection", groups)


class Batch(dict):
    """Sample separators have no sequence ID, as in the fast tokenizer."""

    def sequence_ids(self, index: int) -> list[int | None]:
        return [None, 0, None, None, 1] + [1] * (len(self["input_ids"][index]) - 6) + [None]


@pytest.fixture
def tokenizer(monkeypatch: pytest.MonkeyPatch) -> Mock:
    def encode(text: str | list[str], passages: list[str] | None = None, **kwargs: object) -> dict:
        if passages is None:
            assert kwargs["add_special_tokens"] is False
            return {"input_ids": [1, 2]}
        assert text == ["issue"] * len(passages)
        assert kwargs == {
            "padding": False, "truncation": "longest_first",
            "max_length": 512, "return_tensors": None,
        }
        return Batch(input_ids=[[0, 3, 2, 2, int(p), *([42] if p == "8" else []), 2]
                                for p in passages])

    fake = Mock(side_effect=encode)
    monkeypatch.setattr(tokens.bge, "load_tokenizer", lambda: fake)
    return fake


def test_round_trip_and_shared_negatives(tmp_path: Path, tokenizer: Mock) -> None:
    pilot = sample()
    with tokens.open_cache(pilot, tmp_path) as cache:
        assert not cache.hit
        first = cache.group(0)
        assert first[0] == (0, 3, 2, 2, 8, 42, 2)
        assert [ids[4] for ids in first[1:]] == list(range(1, 8))
        assert cache.group(1)[0][4] == 9
        assert cache.group(1)[1:] == first[1:]
        report = cache.summary()
        assert report["issue_truncated_pairs"] == report["issue_tokens_omitted"] == 16
        assert report["code_truncated_pairs"] == report["code_tokens_omitted"] == 15
        assert (report["min_tokens"], report["p50_tokens"], report["p95_tokens"]) == (6, 6, 7)
        assert report["bytes"] == cache.path.stat().st_size
        for index in (-1, 2):
            with pytest.raises(IndexError):
                cache.group(index)
    assert [len(c.args[1]) for c in tokenizer.call_args_list if len(c.args) == 2] == [8, 1]
    tokenizer.reset_mock()
    with tokens.open_cache(pilot, tmp_path) as cached:
        assert cached.hit and cached.group(0) == first
        assert cached.summary() == {**report, "cache_hit": True}
    tokenizer.assert_not_called()


def test_selection_and_revision_change_identity(
    tmp_path: Path, tokenizer: Mock, monkeypatch: pytest.MonkeyPatch,
) -> None:
    pilot = sample()
    with tokens.open_cache(pilot, tmp_path) as original:
        assert not original.hit
    with tokens.open_cache(replace(pilot, selection_sha256="changed"), tmp_path) as other:
        assert not other.hit
    monkeypatch.setattr(tokens.bge, "REVISION", "changed")
    with tokens.open_cache(pilot, tmp_path) as revised:
        assert not revised.hit
    assert len({original.path, other.path, revised.path}) == 3


@pytest.mark.parametrize("truncate", [True, False])
def test_damage_is_detected(tmp_path: Path, tokenizer: Mock, truncate: bool) -> None:
    with tokens.open_cache(sample(), tmp_path) as cache:
        path = cache.path
    data = bytearray(path.read_bytes())
    data[-33] ^= 1
    path.write_bytes(data[:8] if truncate else data)
    with pytest.raises(ValueError, match="Incomplete|checksum"):
        with tokens.open_cache(sample(), tmp_path):
            pytest.fail("Damaged cache was accepted")


def test_failed_build_leaves_no_file(tmp_path: Path, tokenizer: Mock) -> None:
    tokenizer.side_effect = ValueError("Interrupted")
    with pytest.raises(ValueError, match="Interrupted"):
        with tokens.open_cache(sample(), tmp_path):
            pytest.fail("Failed build was published")
    assert not list(tmp_path.iterdir())
