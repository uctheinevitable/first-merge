"""Read completed validation evidence without starting a search or fetching datasets."""

from dataclasses import dataclass
import json

import psycopg

from backend.api.comparisons import METRICS, comparisons
from backend.api.pilot_results import pilot_results
from backend.api.ranking_reports import ranking_report
from database.connection import connect
from database.queries.accounting import report as cost_report
from ml.data.benchmarks import CACHE, DATASETS
from ml.eval.report import report


CLUE_LABELS = {
    "file_path": "File path", "traceback": "Traceback",
    "function_or_class": "Function or class", "no_clue": "No detected clue",
}
FILTERS = {
    "all": "All", "complete": "All found", "partial": "Some found",
    "miss": "Missed top 5", "no_target": "Excluded", "error": "Errors",
}
PAGE_SIZE = 10
REPORTS = CACHE.parent / "benchmarks" / "evaluation"


@dataclass(frozen=True)
class Evidence:
    instance: str
    status: str
    reason: str | None
    targets: list[str]
    retrieved: list[str]
    hits: int | None
    first_rank: int | None
    candidate_hits: int | None


def _audit(revision: str) -> dict[str, int] | None:
    """Only show audit totals for the pinned dataset pair used by this run."""
    try:
        payload = json.loads((CACHE / "audit.json").read_text(encoding="utf-8"))
        sources = [(row["name"], row["split"], row["revision"]) for row in payload["sources"]]
        if revision != DATASETS[0].revision or sources != [
            (item.name, item.split, item.revision) for item in DATASETS
        ]:
            return None
        counts = payload["summary"]
        keys = ("train_instances", "test_instances", "shared_repositories",
                "possible_shared_instances", "eligible_without_shared_repositories")
        if all(type(counts[key]) is int and counts[key] >= 0 for key in keys):
            return {key: counts[key] for key in keys}
    except (OSError, KeyError, TypeError, ValueError):
        pass
    return None


def _evidence(conn: psycopg.Connection, run: int) -> list[Evidence]:
    # Rank distinct files by their best chunk, exactly as in score_issue.
    rows = conn.execute("""
        WITH best AS (
            SELECT p.result_id, p.path, min(p.position) AS first_position
            FROM retrieval_predictions p JOIN evaluation_results e ON e.id = p.result_id
            WHERE e.run_id = %s AND p.stage = 'final'
            GROUP BY p.result_id, p.path
        )
        SELECT e.instance_id, e.outcome, e.reason, e.target_paths,
               (array_agg(b.path ORDER BY b.first_position)
                   FILTER (WHERE b.path IS NOT NULL))[1:5],
               e.hits_at_5, e.first_rank, e.candidate_hits_at_50
        FROM evaluation_results e LEFT JOIN best b ON b.result_id = e.id
        WHERE e.run_id = %s GROUP BY e.id ORDER BY e.instance_id
    """, (run, run)).fetchall()
    items = []
    for key, outcome, reason, targets, files, hits, rank, candidates in rows:
        if outcome == "scored":
            outcome = "complete" if hits == len(targets) else "partial" if hits else "miss"
        items.append(Evidence(key, outcome, reason, targets, files or [], hits, rank, candidates))
    return items


def dashboard(outcome: str, page: int) -> dict[str, object]:
    """Keep the last completed baseline visible while a newer run is in progress."""
    with connect() as conn:
        costs = cost_report(conn)
        row = conn.execute("""
            SELECT id FROM evaluation_runs
            WHERE method = 'bm25' AND split_name = 'validation' AND status = 'completed'
            ORDER BY finished_at DESC, id DESC LIMIT 1
        """).fetchone()
        if row is None:
            return {"costs": costs}
        data = report(conn, row[0])
        items = _evidence(conn, row[0])

    counts = {key: sum(item.status == key for item in items) for key in FILTERS}
    counts["all"] = len(items)
    selected = [item for item in items if outcome == "all" or item.status == outcome]
    pages = max(1, (len(selected) + PAGE_SIZE - 1) // PAGE_SIZE)
    page = min(page, pages)
    start = (page - 1) * PAGE_SIZE
    digest = str(data["manifest_sha256"])
    instances = {i.instance for i in items}
    return {
        "costs": costs,
        "pilot": pilot_results(REPORTS, CACHE.parent / "training", digest,
                               {i.instance: i.targets for i in items}),
        "tables": comparisons(REPORTS, digest, instances),
        "ranking": ranking_report(REPORTS, digest, instances),
        "comparison_metrics": METRICS,
        "result": data, "audit": _audit(str(data["dataset_revision"])),
        "clue_labels": CLUE_LABELS, "filters": FILTERS, "counts": counts,
        "outcome": outcome, "page_number": page, "page_count": pages,
        "evidence": selected[start:start + PAGE_SIZE],
    }
