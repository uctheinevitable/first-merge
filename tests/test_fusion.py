"""Sample data for exact RRF arithmetic, candidate coverage and stable ordering."""

from uuid import UUID

import pytest

from backend.retrieve.fusion import reciprocal_rank_fusion


A, B, C = (UUID(int=i) for i in range(1, 4))


def test_shared_result_can_overtake_both_leaders() -> None:
    hits = reciprocal_rank_fusion([A, C], [B, C])
    assert [hit.chunk_id for hit in hits] == [C, A, B]
    assert hits[0].score == pytest.approx(2 / 62)
    assert (hits[0].bm25_rank, hits[0].dense_rank) == (2, 2)
    assert hits[1].score == pytest.approx(1 / 61)
    assert hits[1].dense_rank is None
    assert hits[2].bm25_rank is None


def test_duplicate_ids_cannot_vote_twice_or_push_other_ranks_down() -> None:
    assert reciprocal_rank_fusion([B, B, A], [A, A]) == reciprocal_rank_fusion([B, A], [A])


def test_ties_at_cutoff_use_uuid_independently_of_method_order() -> None:
    for left, right in (([A, B], [B, A]), ([B, A], [A, B])):
        assert reciprocal_rank_fusion(left, right, limit=1)[0].chunk_id == A


def test_missing_rankings_and_custom_constant() -> None:
    assert reciprocal_rank_fusion([], []) == []
    assert reciprocal_rank_fusion([A], [], limit=0) == []
    assert [hit.score for hit in reciprocal_rank_fusion([], [C, B], k=0)] == [1.0, 0.5]
    with pytest.raises(ValueError, match="nonnegative"):
        reciprocal_rank_fusion([A], [B], k=-1)


def test_cap_applies_after_combining_the_full_lists() -> None:
    ids = [UUID(int=i) for i in range(1, 100)]
    hits = reciprocal_rank_fusion(ids[:50], ids[50:] + [ids[49]])
    # The shared chunk is last in both lists but gets two contributions.
    assert len(hits) == len({hit.chunk_id for hit in hits}) == 50
    assert hits[0].chunk_id == ids[49]
