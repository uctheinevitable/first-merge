"""Compare AST and fixed-window validation evidence on exactly the same issues."""

import argparse
from copy import deepcopy
from dataclasses import asdict, dataclass
import json
from random import Random
from statistics import quantiles
from uuid import uuid4

import psycopg

from backend.index.chunk_cache import VERSIONS
from backend.index.fixed_chunks import VERSION as FIXED_VERSION
from database.connection import connect
from database.queries.experiments import checkpoint
from ml.data.split import SEED
from ml.eval.metrics import IssueScore, summarize
from ml.eval.pilot import REPORTS


@dataclass(frozen=True)
class Evidence:
    """Measurements for one scored position, including the file coverage denominator."""

    score: IssueScore
    seconds: float
    peak: int | None
    chunks: int
    truncated: int
    skipped: int


def _read(conn: psycopg.Connection, run: int) -> tuple[dict[str, tuple], dict[str, Evidence]]:
    rows = conn.execute("""
        SELECT r.instance_id, r.repository, r.base_commit, r.target_paths, r.outcome,
               r.hits_at_5, r.candidate_hits_at_50, r.first_rank, r.latency_ms,
               m.index_seconds, m.peak_allocated_bytes, m.chunks, m.truncated,
               (m.details->>'skipped')::integer
        FROM evaluation_results r LEFT JOIN retrieval_measurements m ON m.result_id = r.id
        WHERE r.run_id = %s ORDER BY r.instance_id
    """, (run,))
    identities = {}
    scored = {}
    for key, repo, commit, targets, outcome, hits, candidates, rank, ms, *cost in rows:
        identities[key] = (repo, commit, targets, outcome)
        if outcome == "scored":
            if cost[0] is None:
                raise ValueError("Missing measurements for a scored issue")
            scored[key] = Evidence(IssueScore(len(targets), hits, candidates, rank, ms), *cost)
    return identities, scored


def metrics(rows: list[Evidence]) -> dict[str, float | None]:
    """Compute file metrics from counts and scratch costs over the same paired rows."""
    summary = asdict(summarize([row.score for row in rows]))
    values = {key: summary[key] for key in (
        "acc_at_5", "recall_at_5", "mrr", "candidate_recall_at_50", "p50_ms", "p95_ms",
    )}
    peaks = [row.peak for row in rows if row.peak is not None]
    values["index_seconds"] = sum(row.seconds for row in rows)
    values["peak_mib"] = max(peaks) / 2**20 if len(peaks) == len(rows) and peaks else None
    return values


def paired_intervals(
    ast: list[Evidence], fixed: list[Evidence], *, draws: int = 2000,
) -> dict[str, list[float]]:
    """Resample aligned issue positions together. Intervals describe fixed minus AST."""
    if not ast or len(ast) != len(fixed) or draws < 2:
        raise ValueError("Expected aligned nonempty samples and at least two draws")
    rng = Random(SEED)
    differences: dict[str, list[float]] = {}
    for _ in range(draws):
        sample = rng.choices(range(len(ast)), k=len(ast))
        left = metrics([ast[i] for i in sample])
        right = metrics([fixed[i] for i in sample])
        for key, a in left.items():
            b = right[key]
            if a is not None and b is not None:
                differences.setdefault(key, []).append(b - a)
    result = {}
    for key, values in differences.items():
        cuts = quantiles(values, n=40, method="inclusive")
        result[key] = [cuts[0], cuts[-1]]
    return result


def compare(conn: psycopg.Connection, ast_run: int, fixed_run: int) -> dict[str, object]:
    """Require matching recipes except for Python boundaries. Never select on partial data."""
    original, left_state = checkpoint(conn, ast_run)
    alternate, right_state = checkpoint(conn, fixed_run)
    expected = deepcopy(original)
    recipe = expected["settings"]
    if not isinstance(recipe, dict) or recipe.get("chunkers") != VERSIONS:
        raise ValueError("First run must use the current AST chunker")
    recipe["chunkers"] = {**VERSIONS, ".py": FIXED_VERSION}
    if alternate != expected:
        raise ValueError("Expected a matching fixed run with only Python chunking changed")
    left_ids, left = _read(conn, ast_run)
    right_ids, right = _read(conn, fixed_run)
    for key in left_ids.keys() & right_ids.keys():
        if left_ids[key][:3] != right_ids[key][:3]:
            raise ValueError("Mismatched repository, commit or targets")
    keys = sorted(left.keys() & right.keys())
    if not keys:
        raise ValueError("No common scored issues yet")
    complete = (
        left_state == right_state == "completed" and left_ids == right_ids
        and len(left_ids) == original["expected_count"]
        and all(row[-1] != "error" for row in left_ids.values())
    )
    a, b = [left[k] for k in keys], [right[k] for k in keys]
    result = {
        "scope": "Frozen validation subset" if complete else "Partial paired subset only",
        "ast_run": ast_run, "fixed_run": fixed_run, "method": original["method"],
        "manifest_sha256": original["manifest_sha256"], "expected": original["expected_count"],
        "paired": len(keys), "ast_saved": len(left_ids), "fixed_saved": len(right_ids),
        "ast_only_scored": sorted(left.keys() - right.keys()),
        "fixed_only_scored": sorted(right.keys() - left.keys()),
        "ast": metrics(a), "fixed": metrics(b),
        "paired_ids": keys, "bootstrap_seed": SEED, "bootstrap_draws": 2000 if complete else 0,
        "fixed_minus_ast_95": paired_intervals(a, b) if complete else {},
    }
    for label, rows in (("ast", a), ("fixed", b)):
        result[label + "_coverage"] = {
            "chunks": sum(r.chunks for r in rows), "truncated": sum(r.truncated for r in rows),
            "skipped_files": sum(r.skipped for r in rows),
        }
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--ast", required=True, type=int)
    parser.add_argument("--fixed", required=True, type=int)
    args = parser.parse_args()
    try:
        with connect() as conn:
            conn.execute("SET TRANSACTION ISOLATION LEVEL REPEATABLE READ, READ ONLY")
            result = compare(conn, args.ast, args.fixed)
        REPORTS.mkdir(parents=True, exist_ok=True)
        path = REPORTS / f"chunking-{args.ast}-{args.fixed}-{uuid4().hex}.json"
        path.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n", encoding="utf-8")
        print(json.dumps({k: v for k, v in result.items() if k != "paired_ids"}, indent=2))
        print(f"Report: {path}")
    except psycopg.Error as error:
        parser.exit(1, f"Database read failed ({error.sqlstate or type(error).__name__}).\n")
    except (ValueError, OSError) as error:
        parser.exit(1, f"{error}\n")


if __name__ == "__main__":
    main()
