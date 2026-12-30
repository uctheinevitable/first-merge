"""Audit a completed reranking run using only committed validation evidence."""

import argparse
from collections import Counter, defaultdict
from dataclasses import asdict, replace
import json
from math import isclose
from uuid import uuid4

import psycopg

from backend.retrieve.fusion import DEPTH
from database.connection import connect
from database.queries.experiments import checkpoint
from ml.data.split import SEED
from ml.eval.chunking import Evidence, paired_intervals, read_evidence
from ml.eval.metrics import score_issue, summarize
from ml.eval.pilot import REPORTS
from ml.eval.report import CLUES


def _orders(
    stages: dict[str, list[tuple]], details: dict[str, object],
) -> tuple[list[str], list[str], list[dict[str, int]]]:
    """Check every citation against its original position before interpreting omissions."""
    before, after = stages.get("candidate", []), stages.get("final", [])
    omissions = details.get("omissions_by_final_rank")
    if (not isinstance(omissions, list) or not 1 <= len(before) <= DEPTH
            or len(before) != len(after) or len(after) != len(omissions)):
        raise ValueError("Incomplete ranking evidence")
    positions = list(range(1, len(before) + 1))
    if any([row[0] for row in order] != positions for order in (before, after)):
        raise ValueError("Missing ranking positions")
    for row, pair in zip(after, omissions, strict=True):
        if not isinstance(pair, dict) or any(
            type(pair.get(k)) is not int or pair[k] < 0 for k in ("input_rank", "issue", "code")
        ):
            raise ValueError("Invalid BGE omission counts")
        rank = pair["input_rank"]
        if rank not in positions or before[rank - 1][1:] != row[1:]:
            raise ValueError("Reranked citation differs from its original input")
    return [r[2] for r in before], [r[2] for r in after], omissions


def diagnose(targets: list[str], before: list[str], after: list[str]) -> dict[str, object]:
    """Count full-coverage transitions separately from individual file movements."""
    old = list(dict.fromkeys(before))
    new = list(dict.fromkeys(after))
    expected = set(targets)
    left, right = expected.intersection(old[:5]), expected.intersection(new[:5])
    transition = {
        (True, True): "kept", (True, False): "lost",
        (False, True): "gained", (False, False): "missed_both",
    }[left == expected, right == expected]
    return {
        "transition": transition, "over_budget": len(expected) > 5,
        "missing_from_candidates": sorted(expected.difference(old)),
        "below_top_five": sorted(expected.intersection(new[5:])),
        "demoted": sorted(left - right), "promoted": sorted(right - left),
    }


def _summary(rows: list[Evidence]) -> dict[str, object]:
    return asdict(summarize([row.score for row in rows]))


def analyze(conn: psycopg.Connection, run: int) -> dict[str, object]:
    """Pair identical issue IDs and validate stored metrics before bootstrapping."""
    config, state = checkpoint(conn, run)
    if state != "completed" or config["method"] not in ("hybrid_reranked", "dense_reranked"):
        raise ValueError("Expected a completed reranking run")
    identities, scored = read_evidence(conn, run)
    settings = config["settings"]
    clues = settings.get("clues") if isinstance(settings, dict) else None
    if (not scored or len(identities) != config["expected_count"]
            or not isinstance(clues, dict) or identities.keys() != clues.keys()):
        raise ValueError("Incomplete validation sample")
    rankings: dict[str, dict[str, list[tuple]]] = defaultdict(lambda: defaultdict(list))
    for key, stage, *row in conn.execute("""
        SELECT r.instance_id, p.stage, p.position, p.chunk_id, p.path, p.start_line, p.end_line
        FROM evaluation_results r JOIN retrieval_predictions p ON p.result_id = r.id
        WHERE r.run_id = %s ORDER BY r.instance_id, p.stage, p.position
    """, (run,)):
        rankings[key][stage].append(tuple(row))
    measurements = dict(conn.execute("""
        SELECT r.instance_id, m.details FROM evaluation_results r
        JOIN retrieval_measurements m ON m.result_id = r.id WHERE r.run_id = %s
    """, (run,)).fetchall())
    if rankings.keys() != scored.keys() or measurements.keys() != scored.keys():
        raise ValueError("Ranking or measurement coverage differs from scored issues")

    original: list[Evidence] = []
    final: list[Evidence] = []
    issues = {}
    transitions = Counter(dict.fromkeys(("kept", "lost", "gained", "missed_both"), 0))
    flags: Counter[str] = Counter()
    for key, evidence in scored.items():
        repo, commit, targets, _ = identities[key]
        details = measurements[key]
        before, after, omissions = _orders(rankings[key], details)
        elapsed = evidence.score.latency_ms
        if not isclose(details["search_ms"] + details["rerank_ms"], elapsed):
            raise ValueError(f"Inconsistent latency for {key}")
        old = score_issue(targets, before, candidate_chunks=before, latency_ms=details["search_ms"])
        new = score_issue(targets, after, candidate_chunks=before, latency_ms=elapsed)
        if old is None or new != evidence.score:
            raise ValueError(f"Inconsistent saved metrics for {key}")
        original.append(replace(evidence, score=old))
        final.append(evidence)
        diagnosis = diagnose(targets, before, after)
        transitions[str(diagnosis["transition"])] += 1
        # These are overlapping observations. A truncated target window may
        # still contain the relevant code, and a skipped file may be unrelated.
        observations = {
            "missing_target": bool(diagnosis["missing_from_candidates"]),
            "target_below_five": bool(diagnosis["below_top_five"]),
            "over_budget": len(targets) > 5,
            "skipped_files": evidence.skipped > 0,
            "dense_query_trimmed": evidence.query_omitted > 0,
            "bge_issue_trimmed": any(p["issue"] for p in omissions),
            "bge_target_code_trimmed": any(
                p["code"] for path, p in zip(after, omissions, strict=True) if path in targets
            ),
        }
        flags.update({name: int(present) for name, present in observations.items()})
        issues[key] = {
            "repository": repo, "commit": commit, "targets": targets, "clues": clues[key],
            "before": list(dict.fromkeys(before))[:5], "after": list(dict.fromkeys(after))[:5],
            **diagnosis, "observations": observations,
        }

    intervals = paired_intervals(original, final)
    groups = {}
    for name in (*CLUES, "no_clue"):
        indices = [i for i, key in enumerate(scored) if name in clues[key]]
        groups[name] = {"count": len(indices), "before": _summary([original[i] for i in indices]),
                        "after": _summary([final[i] for i in indices])}
    return {
        "run_id": run, "method": config["method"], "scope": "Frozen validation subset",
        "manifest": config["manifest_sha256"], "paired": len(scored),
        "excluded": {k: v[3] for k, v in identities.items() if k not in scored},
        "before": _summary(original), "after": _summary(final),
        "bootstrap": {"seed": SEED, "draws": 2000, "direction": "after minus before"},
        # Indexing and GPU peaks were shared, so no independent cost delta exists.
        "intervals_95": {k: v for k, v in intervals.items() if k not in ("index_seconds", "peak_mib")},
        "transitions": dict(transitions), "issue_counts": dict(flags), "groups": groups,
        "issues": issues,
    }


def main() -> None:
    """Export local evidence only after all integrity checks finish."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=int, required=True)
    args = parser.parse_args()
    try:
        with connect() as conn:
            result = analyze(conn, args.run)
        REPORTS.mkdir(parents=True, exist_ok=True)
        path = REPORTS / f"rerank-analysis-{args.run}.json"
        temp = path.with_suffix(f".{uuid4().hex}.tmp")
        try:
            temp.write_text(json.dumps(result, indent=2, allow_nan=False), encoding="utf-8")
            temp.replace(path)
        finally:
            temp.unlink(missing_ok=True)
        print(json.dumps({k: v for k, v in result.items() if k not in ("groups", "issues")}, indent=2))
        print(f"Report: {path}")
    except psycopg.Error as error:
        parser.exit(1, f"Database read failed ({error.sqlstate or type(error).__name__}).\n")
    except (OSError, ValueError) as error:
        parser.exit(1, f"Analysis stopped: {error}\n")


if __name__ == "__main__":
    main()
