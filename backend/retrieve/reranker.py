"""Score a short list of issue and code pairs with a pinned local cross-encoder."""

import argparse
from collections.abc import Sequence
from dataclasses import dataclass
from math import isfinite
from typing import Self

import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer
from transformers import BatchEncoding, PreTrainedModel, PreTrainedTokenizerBase

from backend.index.embeddings import WEIGHTS


MODEL = "BAAI/bge-reranker-base"
REVISION = "2cfc18c9415c912f9d8155881c133215df768a70"
MAX_TOKENS = 512
TRUNCATION = "longest_first"


def load_tokenizer(*, offline: bool = True) -> PreTrainedTokenizerBase:
    """Training preparation needs the pinned tokenizer without classifier weights."""
    tokenizer = AutoTokenizer.from_pretrained(
        MODEL, revision=REVISION, cache_dir=WEIGHTS, local_files_only=offline,
        trust_remote_code=False,
    )
    if not tokenizer.is_fast:
        raise ValueError("A fast tokenizer is required to measure each side of the pair.")
    return tokenizer


def encode_pairs(
    tokenizer: PreTrainedTokenizerBase, issue: str, passages: list[str], *, padded: bool,
) -> BatchEncoding:
    """Share the pair budget across training and inference, including separators."""
    return tokenizer(
        [issue] * len(passages), passages, padding=padded, truncation=TRUNCATION,
        max_length=MAX_TOKENS, return_tensors="pt" if padded else None,
    )


def token_count(tokenizer: PreTrainedTokenizerBase, text: str) -> int:
    """Unbounded lengths are for omission accounting only."""
    return len(tokenizer(text, add_special_tokens=False, verbose=False)["input_ids"])


@dataclass(frozen=True)
class ScoredPair:
    """One-based input rank preserves the link to the original citation."""

    input_rank: int
    logit: float
    issue_omitted: int
    code_omitted: int


@dataclass
class Reranker:
    """Reuse the classifier across batches. Higher logits rank earlier for one issue."""

    tokenizer: PreTrainedTokenizerBase
    model: PreTrainedModel

    @classmethod
    def load(cls, *, offline: bool = True) -> Self:
        """Require cached weights unless the caller explicitly allows a download."""
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        bf16 = device.type == "cuda" and torch.cuda.is_bf16_supported()
        options = dict(revision=REVISION, cache_dir=WEIGHTS, local_files_only=offline,
                       trust_remote_code=False)
        tokenizer = load_tokenizer(offline=offline)
        model = AutoModelForSequenceClassification.from_pretrained(
            MODEL, **options, use_safetensors=True, dtype=torch.bfloat16 if bf16 else torch.float32,
        )
        return cls(tokenizer, model.to(device).eval())

    @torch.inference_mode()
    def rank(self, issue: str, passages: Sequence[str], *, batch_size: int = 4) -> list[ScoredPair]:
        """Rank only the supplied candidates. Preserve retrieval order on exact ties."""
        if batch_size < 1 or not issue.strip() or isinstance(passages, str):
            raise ValueError("Supply an issue, a sequence of passages and a positive batch size.")
        if any(not text.strip() for text in passages):
            raise ValueError("Empty code passages cannot be ranked.")
        if not passages:
            return []

        issue_size = token_count(self.tokenizer, issue)
        results: list[ScoredPair] = []
        for start in range(0, len(passages), batch_size):
            batch = list(passages[start:start + batch_size])
            inputs = encode_pairs(self.tokenizer, issue, batch, padded=True)
            logits = self.model(**inputs.to(self.model.device)).logits
            if logits.shape != (len(batch), 1):
                raise ValueError("Expected one relevance logit per pair.")
            for offset, score in enumerate(logits[:, 0].float().cpu().tolist()):
                if not isfinite(score):
                    raise ValueError("Non-finite relevance logit.")
                # Padding and pair separators have no sequence ID and cost neither side text.
                ids = inputs.sequence_ids(offset)
                results.append(ScoredPair(
                    start + offset + 1, score, issue_size - ids.count(0),
                    token_count(self.tokenizer, batch[offset]) - ids.count(1),
                ))
        return sorted(results, key=lambda pair: -pair.logit)


def main() -> None:
    """Check local inference on sample data without accessing a repository or database."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--download", action="store_true", help="Allow fetching the pinned model")
    args = parser.parse_args()
    reranker = Reranker.load(offline=not args.download)
    print("Sample data |", MODEL, REVISION, reranker.model.device, reranker.model.dtype)
    passages = ["return sum(prices)", "return list(dict.fromkeys(items))"]
    for rank, pair in enumerate(reranker.rank("Remove duplicate items while preserving order",
                                              passages), 1):
        print(f"Rank {rank} | input {pair.input_rank} | logit {pair.logit:.4f} | "
              f"omitted issue/code {pair.issue_omitted}/{pair.code_omitted} | "
              f"{passages[pair.input_rank - 1]}")


if __name__ == "__main__":
    main()
