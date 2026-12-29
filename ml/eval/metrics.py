"""File-level retrieval metrics for ranked code chunks, independent of the retriever."""

from collections.abc import Iterable
from dataclasses import dataclass
from itertools import islice
from math import isfinite
from statistics import fmean, quantiles


@dataclass(frozen=True)
class IssueScore:
    """Store counts so partial matches remain inspectable after aggregation."""

    target_count: int
    hits_at_5: int
    candidate_hits_at_50: int
    first_rank: int | None
    latency_ms: float

    @property
    def reciprocal_rank(self) -> float:
        return 0.0 if self.first_rank is None else 1 / self.first_rank


@dataclass(frozen=True)
class Summary:
    """Quality values are fractions. A run without scorable issues has no metrics."""

    total: int
    scored: int
    no_target: int
    over_five_targets: int
    acc_at_5: float | None = None
    recall_at_5: float | None = None
    mrr: float | None = None
    candidate_recall_at_50: float | None = None
    p50_ms: float | None = None
    p95_ms: float | None = None


def score_issue(
    targets: Iterable[str],
    ranked_chunks: Iterable[str],
    *,
    candidate_chunks: Iterable[str],
    latency_ms: float,
) -> IssueScore | None:
    """Accept paths in descending chunk score order, with ties resolved by the caller.

    Use the original candidate ranking for coverage even after reranking. Return
    None only for an empty target set. A search with no hits still earns zeros.
    """
    if not isfinite(latency_ms) or latency_ms < 0:
        raise ValueError("Latency must be finite and non-negative")
    expected = set(targets)
    if not expected:
        return None

    # The budget is 50 chunks, so repeated paths consume candidate slots.
    candidates = set(islice(candidate_chunks, 50))
    # The first occurrence is the file's highest-scoring chunk. Only unique
    # files consume the five visible positions or advance the reciprocal rank.
    files = list(dict.fromkeys(ranked_chunks))
    first = next((i for i, path in enumerate(files, 1) if path in expected), None)
    return IssueScore(
        target_count=len(expected),
        hits_at_5=len(expected.intersection(files[:5])),
        candidate_hits_at_50=len(expected & candidates),
        first_rank=first,
        latency_ms=latency_ms,
    )


def summarize(scores: Iterable[IssueScore | None]) -> Summary:
    """Average per issue so a large patch cannot dominate the validation set."""
    entries = list(scores)
    rows = [score for score in entries if score is not None]
    if not rows:
        return Summary(len(entries), 0, len(entries), 0)

    # Inclusive percentiles interpolate between observed timings, including
    # both endpoints. One measured request has the same p50 and p95.
    times = [row.latency_ms for row in rows]
    if len(times) == 1:
        p50 = p95 = times[0]
    else:
        cuts = quantiles(times, n=100, method="inclusive")
        p50, p95 = cuts[49], cuts[94]
    return Summary(
        total=len(entries),
        scored=len(rows),
        no_target=len(entries) - len(rows),
        over_five_targets=sum(row.target_count > 5 for row in rows),
        acc_at_5=fmean(row.hits_at_5 == row.target_count for row in rows),
        recall_at_5=fmean(row.hits_at_5 / row.target_count for row in rows),
        mrr=fmean(row.reciprocal_rank for row in rows),
        candidate_recall_at_50=fmean(row.candidate_hits_at_50 / row.target_count for row in rows),
        p50_ms=p50,
        p95_ms=p95,
    )
