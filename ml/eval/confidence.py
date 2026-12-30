"""Estimate how well the leading hybrid score identifies a useful starting file."""

import argparse
from dataclasses import dataclass
import json
from math import isfinite
from uuid import uuid4

import psycopg

from backend.retrieve.fusion import DEPTH, RRF_K
from database.connection import connect
from database.queries.experiments import checkpoint
from ml.eval.chunking import read_evidence
from ml.eval.metrics import score_issue
from ml.eval.pilot import REPORTS


@dataclass(frozen=True)
class Observation:
    """One scored validation issue. The leading score is a ranking signal only."""

    score: float
    first_hit: bool
    full_hit: bool


def _group(rows: list[Observation]) -> dict[str, int | float | None]:
    """Keep undefined rates distinct from measured zero accuracy."""
    n = len(rows)
    hits = sum(row.first_hit for row in rows)
    return {
        "count": n, "first_hits": hits, "first_accuracy": hits / n if n else None,
        "acc_at_5": sum(row.full_hit for row in rows) / n if n else None,
    }


def sweep(rows: list[Observation]) -> dict[str, object]:
    """Maximize balanced accuracy, preferring fewer warnings on exact ties.

    A zero cutoff is the no-warning baseline. Other cutoffs are scores that
    two equal ranks would achieve. Unequal ranks can produce similar scores.
    """
    if not rows or any(not isfinite(r.score) or not 0 < r.score <= 2 / (RRF_K + 1) for r in rows):
        raise ValueError("Expected nonempty, valid hybrid scores")
    hits = sum(row.first_hit for row in rows)
    misses = len(rows) - hits
    table = []
    selected = 0
    best = -1
    for cutoff in [0.0, *(2 / (RRF_K + rank) for rank in (DEPTH, 20, 10, 5, 2))]:
        accepted = [r for r in rows if r.score >= cutoff]
        warned = [r for r in rows if r.score < cutoff]
        retained = sum(r.first_hit for r in accepted)
        caught = sum(not r.first_hit for r in warned)
        # Use the common numerator for selection to avoid floating-point ties.
        utility = retained * misses + caught * hits
        if utility > best:
            selected, best = len(table), utility
        table.append({
            "cutoff": cutoff, "coverage": len(accepted) / len(rows),
            "accepted": _group(accepted), "warned": _group(warned),
            "misses_flagged": caught, "correct_starts_flagged": hits - retained,
            "balanced_accuracy": utility / (2 * hits * misses) if hits and misses else None,
        })
    return {"scored": len(rows), "selected_index": selected, "thresholds": table}


def analyze(conn: psycopg.Connection, run: int) -> dict[str, object]:
    """Read original hybrid candidates only. BGE logits use a different scale."""
    config, state = checkpoint(conn, run)
    settings = config["settings"]
    if (state != "completed" or config["method"] != "hybrid_reranked"
            or not isinstance(settings, dict) or settings.get("rrf_k") != RRF_K
            or settings.get("depth") != DEPTH):
        raise ValueError("Expected a completed reranking run with matching hybrid settings")
    identities, scored = read_evidence(conn, run)
    if len(identities) != config["expected_count"]:
        raise ValueError("Incomplete validation run")
    observations = {}
    for key, expected, positions, paths, scores in conn.execute("""
        SELECT r.instance_id, jsonb_array_length(m.details->'omissions_by_final_rank'),
               array_agg(p.position ORDER BY p.position), array_agg(p.path ORDER BY p.position),
               array_agg(p.score ORDER BY p.position)
        FROM evaluation_results r JOIN retrieval_measurements m ON m.result_id = r.id
        JOIN retrieval_predictions p ON p.result_id = r.id AND p.stage = 'candidate'
        WHERE r.run_id = %s
        GROUP BY r.id, r.instance_id, jsonb_array_length(m.details->'omissions_by_final_rank')
        ORDER BY r.instance_id
    """, (run,)):
        if (key not in scored or expected != len(paths) or len(paths) > DEPTH
                or positions != list(range(1, len(paths) + 1)) or scores != sorted(scores, reverse=True)):
            raise ValueError(f"Inconsistent hybrid ranking for {key}")
        targets = identities[key][2]
        outcome = score_issue(targets, paths, candidate_chunks=paths, latency_ms=0)
        if outcome is None or outcome.candidate_hits_at_50 != scored[key].score.candidate_hits_at_50:
            raise ValueError(f"Inconsistent candidate coverage for {key}")
        observations[key] = Observation(
            scores[0], outcome.first_rank == 1, outcome.hits_at_5 == outcome.target_count,
        )
    if observations.keys() != scored.keys():
        raise ValueError("Missing hybrid candidates")
    return {
        "run_id": run, "scope": "Frozen validation subset", "manifest": config["manifest_sha256"],
        "rrf_k": RRF_K, "depth": DEPTH, "stage": "candidate",
        "excluded": {key: row[3] for key, row in identities.items() if key not in scored},
        **sweep(list(observations.values())),
    }


def main() -> None:
    """Write an offline threshold comparison without changing the live brief."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=int, required=True)
    args = parser.parse_args()
    try:
        with connect() as conn:
            report = analyze(conn, args.run)
        REPORTS.mkdir(parents=True, exist_ok=True)
        path = REPORTS / f"confidence-{args.run}.json"
        temp = path.with_suffix(f".{uuid4().hex}.tmp")
        try:
            temp.write_text(json.dumps(report, indent=2, allow_nan=False), encoding="utf-8")
            temp.replace(path)
        finally:
            temp.unlink(missing_ok=True)
        table = report["thresholds"]
        index = report["selected_index"]
        assert isinstance(table, list) and isinstance(index, int)
        print(json.dumps({"scored": report["scored"], "excluded": report["excluded"],
                          "baseline": table[0], "selected": table[index]}, indent=2))
        print(f"Report: {path}")
    except psycopg.Error as error:
        parser.exit(1, f"Database read failed ({error.sqlstate or type(error).__name__}).\n")
    except (OSError, ValueError) as error:
        parser.exit(1, f"Analysis stopped: {error}\n")


if __name__ == "__main__":
    main()
