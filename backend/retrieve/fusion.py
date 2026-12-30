"""Fuse ranked chunk IDs without comparing BM25 scores to cosine similarities."""

from collections.abc import Sequence
from dataclasses import dataclass
from uuid import UUID


RRF_K = 60
DEPTH = 50


@dataclass(frozen=True)
class FusedHit:
    """One-based ranks are absent when a retriever did not return this chunk."""

    chunk_id: UUID
    score: float
    bm25_rank: int | None
    dense_rank: int | None


def reciprocal_rank_fusion(
    bm25: Sequence[UUID], dense: Sequence[UUID], *, k: int = RRF_K, limit: int = DEPTH,
) -> list[FusedHit]:
    """Combine best-first lists with equal weight, then cap the union at limit.

    Count only the first occurrence per list. Deduplicate by chunk before
    assigning ranks so repeated entries cannot penalize later candidates.
    """
    if k < 0:
        raise ValueError("RRF k must be nonnegative.")
    if limit <= 0:
        return []
    lexical = {key: i for i, key in enumerate(dict.fromkeys(bm25), 1)}
    semantic = {key: i for i, key in enumerate(dict.fromkeys(dense), 1)}
    hits = []
    for key in lexical.keys() | semantic.keys():
        left, right = lexical.get(key), semantic.get(key)
        score = sum(1 / (k + rank) for rank in (left, right) if rank is not None)
        hits.append(FusedHit(key, score, left, right))
    return sorted(hits, key=lambda hit: (-hit.score, hit.chunk_id))[:limit]
