"""Replay traceback promotion against the original hybrid candidates of a completed run."""

import argparse
from collections import defaultdict
from dataclasses import asdict, replace
from hashlib import sha256
import json
from time import perf_counter
from uuid import uuid4

import duckdb
import psycopg

from backend.retrieve.fusion import DEPTH
from backend.retrieve.tracebacks import boost
from database.connection import connect
from database.queries.evaluation import Prediction
from database.queries.experiments import checkpoint
from ml.data.benchmarks import DATASETS, cached_split
from ml.data.split import MANIFEST, SEED, manifest_bytes, partition
from ml.eval.chunking import Evidence, paired_intervals, read_evidence
from ml.eval.harness import issue_text
from ml.eval.metrics import score_issue, summarize
from ml.eval.pilot import REPORTS
from ml.eval.rerank_analysis import diagnose


def frozen_queries() -> tuple[str, dict[str, str]]:
    """Use test data solely for overlap checks and read only validation issue text."""
    train, test = (cached_split(dataset) for dataset in DATASETS)
    split = partition(train, test)
    manifest = manifest_bytes(split)
    if manifest != MANIFEST.read_bytes():
        raise ValueError("Regenerated split differs from the frozen manifest")
    return sha256(manifest).hexdigest(), {
        row.instance_id: issue_text(train, row) for row in split.validation
    }


def hybrid_orders(
    conn: psycopg.Connection, run: int, digest: str, texts: dict[str, str],
) -> tuple[dict, dict[str, tuple], dict[str, Evidence], dict[str, list[Prediction]], dict[str, float]]:
    """Share checked pre-BGE rankings and search times with validation cache builders."""
    config, state = checkpoint(conn, run)
    if state != "completed" or config["method"] != "hybrid_reranked":
        raise ValueError("Expected a completed hybrid reranking run")
    settings = config["settings"]
    query_hash = sha256(json.dumps(texts, sort_keys=True).encode()).hexdigest()
    if (digest != config["manifest_sha256"] or not isinstance(settings, dict)
            or settings.get("queries_sha256") != query_hash):
        raise ValueError("Frozen manifest or issue text differs from the run")
    identities, scored = read_evidence(conn, run)
    if not scored or identities.keys() != texts.keys() or len(texts) != config["expected_count"]:
        raise ValueError("Incomplete validation coverage")

    # Read the pre-BGE stage only. Match its original search time to each issue.
    orders: dict[str, list[Prediction]] = defaultdict(list)
    times: dict[str, float] = {}
    expected: dict[str, int] = {}
    for key, ms, count, position, *row in conn.execute("""
        SELECT r.instance_id, (m.details->>'search_ms')::double precision,
               jsonb_array_length(m.details->'omissions_by_final_rank'), p.position,
               p.chunk_id, p.path, p.start_line, p.end_line, p.score
        FROM evaluation_results r JOIN retrieval_measurements m ON m.result_id = r.id
        JOIN retrieval_predictions p ON p.result_id = r.id
        WHERE r.run_id = %s AND p.stage = 'candidate'
        ORDER BY r.instance_id, p.position
    """, (run,)):
        if ms is None or position != len(orders[key]) + 1 or position > DEPTH:
            raise ValueError("Missing search time or invalid candidate position")
        orders[key].append(Prediction(*row))
        times[key] = ms
        expected[key] = count
    if orders.keys() != scored.keys() or any(len(orders[k]) != expected[k] for k in scored):
        raise ValueError("Candidate coverage differs from scored issues")
    return settings, identities, scored, dict(orders), times


def replay(
    conn: psycopg.Connection, run: int, digest: str, texts: dict[str, str],
) -> dict[str, object]:
    """Pair saved hybrid order with the same chunks after issue-only promotion."""
    settings, identities, scored, orders, times = hybrid_orders(conn, run, digest, texts)

    before: list[Evidence] = []
    after: list[Evidence] = []
    issues = {}
    transitions = dict.fromkeys(("kept", "lost", "gained", "missed_both"), 0)
    for key, evidence in scored.items():
        items = orders[key]
        start = perf_counter()
        ranked = boost(texts[key], items)
        extra = (perf_counter() - start) * 1000
        targets = identities[key][2]
        left = [p.path for p in items]
        right = [p.path for p in ranked]
        old = score_issue(targets, left, candidate_chunks=left, latency_ms=times[key])
        new = score_issue(targets, right, candidate_chunks=left, latency_ms=times[key] + extra)
        if old is None or new is None or old.candidate_hits_at_50 != evidence.score.candidate_hits_at_50:
            raise ValueError(f"Candidate coverage mismatch for {key}")
        before.append(replace(evidence, score=old))
        after.append(replace(evidence, score=new))
        change = diagnose(targets, left, right)
        transitions[str(change["transition"])] += 1
        issues[key] = {
            **change, "changed": items != ranked, "boost_ms": extra,
            "before": list(dict.fromkeys(left))[:5], "after": list(dict.fromkeys(right))[:5],
        }

    def summary(rows: list[Evidence]) -> dict[str, object]:
        return asdict(summarize([row.score for row in rows]))

    # The clue group is fixed before scoring, including unmatched tracebacks.
    clues = settings["clues"]
    trace = [i for i, key in enumerate(scored) if "traceback" in clues[key]]
    intervals = paired_intervals(before, after)
    return {
        "run_id": run, "manifest": digest, "scope": "Frozen validation subset",
        "rule": "Python traceback line, then path, stable hybrid ties v1",
        "paired": len(scored), "excluded": {k: v[3] for k, v in identities.items() if k not in scored},
        "changed_orders": sum(row["changed"] for row in issues.values()),
        "transitions": transitions, "before": summary(before), "after": summary(after),
        "traceback_group": {"before": summary([before[i] for i in trace]),
                            "after": summary([after[i] for i in trace])},
        "timing": "Saved hybrid search plus separately measured CPU replay",
        "bootstrap": {"seed": SEED, "draws": 2000, "direction": "boosted minus hybrid"},
        "intervals_95": {k: v for k, v in intervals.items() if k not in ("index_seconds", "peak_mib")},
        "issues": issues,
    }


def main() -> None:
    """Save a local report without altering the completed experiment."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=int, required=True)
    args = parser.parse_args()
    try:
        digest, texts = frozen_queries()
        with connect() as conn:
            result = replay(conn, args.run, digest, texts)
        REPORTS.mkdir(parents=True, exist_ok=True)
        path = REPORTS / f"traceback-boost-{args.run}.json"
        temp = path.with_suffix(f".{uuid4().hex}.tmp")
        try:
            temp.write_text(json.dumps(result, indent=2, allow_nan=False), encoding="utf-8")
            temp.replace(path)
        finally:
            temp.unlink(missing_ok=True)
        print(json.dumps({k: v for k, v in result.items() if k != "issues"}, indent=2))
        print(f"Report: {path}")
    except psycopg.Error as error:
        parser.exit(1, f"Database read failed ({error.sqlstate or type(error).__name__}).\n")
    except (OSError, ValueError, duckdb.Error) as error:
        parser.exit(1, f"Replay stopped: {error}\n")


if __name__ == "__main__":
    main()
