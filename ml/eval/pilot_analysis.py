"""Compare three file rankings while preserving every frozen candidate slot."""

from collections import Counter
from dataclasses import asdict, dataclass, replace
from math import isfinite

from backend.retrieve.reranker import ScoredPair
from ml.data.split import SEED
from ml.eval.chunking import Evidence, paired_intervals
from ml.eval.metrics import score_issue, summarize
from ml.eval.report import clues
from ml.eval.rerank_analysis import diagnose
from ml.train.validation_cache import ValidationIssue


METHODS = ("hybrid", "pretrained", "tuned")
COMPARISONS = (("hybrid", "pretrained"), ("hybrid", "tuned"), ("pretrained", "tuned"))


@dataclass(frozen=True)
class Replay:
    """Scores in descending order. Input ranks are one-based hybrid positions."""

    pairs: tuple[ScoredPair, ...]
    milliseconds: float

    def omissions(self) -> dict[int, tuple[int, int]]:
        """Align token omissions by hybrid position across different final orders."""
        return {p.input_rank: (p.issue_omitted, p.code_omitted) for p in self.pairs}

    def order(self, size: int) -> list[int]:
        """Reject incomplete permutations even when repeated files hide missing chunks."""
        ranks = [p.input_rank for p in self.pairs]
        if (not size or sorted(ranks) != list(range(1, size + 1))
                or not isfinite(self.milliseconds) or self.milliseconds < 0
                or any(not isfinite(p.logit) or min(p.issue_omitted, p.code_omitted) < 0
                       for p in self.pairs)
                or ranks != [p.input_rank for p in sorted(self.pairs, key=lambda p: (-p.logit, p.input_rank))]):
            raise ValueError("Invalid reranker order, scores or timing")
        return ranks


def analyze(
    issues: tuple[ValidationIssue, ...], evidence: dict[str, Evidence],
    pretrained: dict[str, Replay], tuned: dict[str, Replay], *, draws: int = 2000,
) -> dict:
    """Use the same issue ordering for bootstrap samples, including retrieval misses."""
    keys = [item.ranking.instance.instance_id for item in issues]
    if not keys or len(set(keys)) != len(keys) or any(
        set(keys) != set(rows) for rows in (evidence, pretrained, tuned)
    ):
        raise ValueError("Unpaired validation issues")

    rows: dict[str, list[Evidence]] = {name: [] for name in METHODS}
    details = {}
    failures: Counter[str] = Counter()
    for key, item in zip(keys, issues, strict=True):
        ranking = item.ranking
        targets = list(ranking.targets)
        paths = [p.path for p in ranking.predictions]
        if len(item.passages) != len(paths):
            raise ValueError("Passage count differs from the original ranking")
        base, selected = pretrained[key], tuned[key]
        orders = {"hybrid": list(range(1, len(paths) + 1)),
                  "pretrained": base.order(len(paths)), "tuned": selected.order(len(paths))}
        omissions = selected.omissions()
        if base.omissions() != omissions:
            raise ValueError(f"Different token budgets for {key}")
        times = {"hybrid": 0.0, "pretrained": base.milliseconds, "tuned": selected.milliseconds}
        ranked = {name: [paths[i - 1] for i in order] for name, order in orders.items()}
        results = {}
        for name, files in ranked.items():
            score = score_issue(targets, files, candidate_chunks=paths,
                                latency_ms=ranking.search_ms + times[name])
            if score is None or score.candidate_hits_at_50 != evidence[key].score.candidate_hits_at_50:
                raise ValueError(f"Candidate coverage changed for {key}")
            rows[name].append(replace(evidence[key], score=score))
            results[name] = {"top_five": list(dict.fromkeys(files))[:5], "score": asdict(score),
                             "input_ranks": orders[name], "rerank_ms": times[name]}

        changes = {f"{right}_minus_{left}": diagnose(targets, ranked[left], ranked[right])
                   for left, right in COMPARISONS}
        diagnosis = changes["tuned_minus_hybrid"]
        # These observations overlap. A trimmed window need not have lost the relevant line.
        flags = {
            "missing_target": bool(diagnosis["missing_from_candidates"]),
            "target_below_five": bool(diagnosis["below_top_five"]),
            "over_five_targets": len(targets) > 5,
            "skipped_files": evidence[key].skipped > 0,
            "no_code_clue": clues(ranking.issue) == ["no_clue"],
            "issue_trimmed": any(p.issue_omitted for p in selected.pairs),
            "target_code_trimmed": any(p.code_omitted and paths[p.input_rank - 1] in targets
                                       for p in selected.pairs),
        }
        if diagnosis["transition"] in ("lost", "missed_both"):
            failures.update({name: int(flag) for name, flag in flags.items()})
        details[key] = {
            "repository": ranking.instance.repo, "commit": ranking.instance.base_commit,
            "targets": targets, "clues": clues(ranking.issue), "observations": flags,
            "rankings": results, "changes": changes,
            "candidates": [{"id": str(p.chunk_id), "path": p.path, "start": p.start_line,
                            "end": p.end_line, "issue_omitted": omissions[i][0],
                            "code_omitted": omissions[i][1]}
                           for i, p in enumerate(ranking.predictions, 1)],
        }

    metrics = {name: asdict(summarize([row.score for row in values])) for name, values in rows.items()}
    comparisons = {}
    for left, right in COMPARISONS:
        name = f"{right}_minus_{left}"
        counts = Counter(d["changes"][name]["transition"] for d in details.values())
        intervals = paired_intervals(rows[left], rows[right], draws=draws)
        # Both sides reuse one index. Only ranking metrics and latency vary.
        intervals = {k: v for k, v in intervals.items() if k not in ("index_seconds", "peak_mib")}
        comparisons[name] = {
            "transitions": {k: counts[k] for k in ("kept", "gained", "lost", "missed_both")},
            "delta": {k: metrics[right][k] - metrics[left][k] for k in intervals},
            "intervals_95": intervals,
        }
    return {"metrics": metrics, "comparisons": comparisons, "tuned_miss_flags": dict(failures),
            "bootstrap": {"seed": SEED, "draws": draws}, "issues": details}
