"""Reconstruct validation metrics from committed issue outcomes, including resumed work."""

from dataclasses import asdict
import re

import psycopg

from ml.eval.metrics import IssueScore, summarize


# These are text clues, not verified symbols. An issue can satisfy multiple rules.
CLUES = {
    "file_path": re.compile(r"\b[\w.-]+(?:/[\w.-]+)*\.py\b"),
    "traceback": re.compile(r'Traceback \(most recent call last\)|File "[^"]+", line \d+'),
    "function_or_class": re.compile(r"\b(?:def|class)\s+[A-Za-z_]\w*|\b[A-Za-z_]\w*\s*\(|\b[A-Z]\w*[a-z][A-Z]\w*\b"),
}


def clues(text: str) -> list[str]:
    """Use issue text alone so the repair patch cannot influence group membership."""
    return [name for name, pattern in CLUES.items() if pattern.search(text)] or ["no_clue"]


def report(conn: psycopg.Connection, run_id: int, *, method: str = "bm25") -> dict[str, object]:
    """Return coverage for every position and quality only for measured searches."""
    run = conn.execute("""
        SELECT status, expected_count, manifest_sha256, settings, seed, dataset_revision
        FROM evaluation_runs WHERE id = %s AND split_name = 'validation' AND method = %s
    """, (run_id, method)).fetchone()
    if run is None:
        raise ValueError(f"Unknown {method.upper()} validation run")
    status, expected, digest, settings, seed, revision = run
    rows = conn.execute("""
        SELECT instance_id, repository, outcome, reason, cardinality(target_paths),
               hits_at_5, candidate_hits_at_50, first_rank, latency_ms
        FROM evaluation_results WHERE run_id = %s ORDER BY instance_id
    """, (run_id,)).fetchall()
    scored: list[IssueScore] = []
    repos: dict[str, list[IssueScore]] = {}
    groups: dict[str, list[IssueScore]] = {key: [] for key in (*CLUES, "no_clue")}
    excluded: dict[str, str] = {}
    errors: dict[str, str] = {}
    for key, repo, outcome, reason, *counts in rows:
        repos.setdefault(repo, [])
        if outcome != "scored":
            (errors if outcome == "error" else excluded)[key] = reason
            continue
        score = IssueScore(*counts)
        scored.append(score)
        repos[repo].append(score)
        for name in settings["clues"][key]:
            groups[name].append(score)

    return {
        "run_id": run_id, "scope": "Frozen SWE-bench validation subset",
        "status": status, "seed": seed, "manifest_sha256": digest, "dataset_revision": revision,
        "coverage": {"expected": expected, "saved": len(rows), "scored": len(scored),
                     "no_target": len(excluded), "errors": len(errors), "pending": expected - len(rows)},
        "excluded": excluded, "errors": errors,
        "scored_metrics": asdict(summarize(scored)),
        "by_repository": {name: asdict(summarize(items)) for name, items in repos.items()},
        "by_clue": {name: asdict(summarize(items)) for name, items in groups.items()},
    }
