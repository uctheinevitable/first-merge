"""Compare keyword, dense and fused search on the same fixed-window issues."""

import argparse
from itertools import combinations
import json
from typing import Any
from uuid import uuid4

import psycopg

from backend.index.embeddings import JINA
from backend.index.fixed_chunks import VERSION
from backend.retrieve.fusion import RRF_K
from database.connection import connect
from database.queries.experiments import checkpoint
from ml.data.split import SEED
from ml.eval.chunking import metrics, paired_intervals, read_evidence
from ml.eval.pilot import REPORTS


def _validate(configs: list[dict[str, Any]]) -> None:
    """Hold input, host and window settings constant while allowing CPU-only BM25."""
    if [c["method"] for c in configs] != ["bm25_fixed", "dense", "hybrid"]:
        raise ValueError("Expected fixed BM25, dense and hybrid run IDs in that order")
    keyword, dense, hybrid = configs
    for field in ("dataset", "dataset_revision", "manifest_sha256", "seed", "expected_count"):
        if any(c[field] != keyword[field] for c in configs):
            raise ValueError(f"Different {field} across runs")
    for field in ("processor", "machine", "os"):
        if any(c["hardware"][field] != keyword["hardware"][field] for c in configs):
            raise ValueError("Runs used different hosts")
    baseline, vector, fused = [c["settings"] for c in configs]
    boundary = {"model": JINA.model, "revision": JINA.revision}
    for recipe in (baseline, vector, fused):
        # The original Jina run recorded its tokenizer implicitly through the model.
        tokenizer = recipe.get("window_tokenizer", {
            "model": recipe.get("model"), "revision": recipe.get("revision"),
        })
        if recipe["chunkers"][".py"] != VERSION or tokenizer != boundary:
            raise ValueError("Expected identical fixed Jina windows")
        for field in ("protocol", "python", "chunkers", "bm25s", "index_version", "query",
                      "queries_sha256", "passage", "collection", "depth", "tie_break"):
            if recipe[field] != baseline[field]:
                raise ValueError(f"Mismatched {field} in retrieval experiment")
        if any(recipe["packages"].get(k) != v for k, v in baseline["packages"].items()):
            raise ValueError("Different tokenizer software")
    if (dense["hardware"] != hybrid["hardware"] or vector["rrf_k"] is not None
            or fused != {**vector, "rrf_k": RRF_K}):
        raise ValueError("Dense and hybrid must share encoder, hardware and search settings")


def compare(conn: psycopg.Connection, bm25: int, dense: int, hybrid: int) -> dict[str, object]:
    """Use a single intersection for every metric and every paired interval."""
    runs = {"bm25": bm25, "dense": dense, "hybrid": hybrid}
    configs, states = zip(*(checkpoint(conn, run) for run in runs.values()), strict=True)
    _validate(list(configs))
    ids, scores = {}, {}
    for name, run in runs.items():
        ids[name], scores[name] = read_evidence(conn, run)
    for a, b in combinations(runs, 2):
        for key in ids[a].keys() & ids[b].keys():
            if ids[a][key][:3] != ids[b][key][:3]:
                raise ValueError("Repository, commit or target paths differ")
    keys = sorted(set.intersection(*(set(rows) for rows in scores.values())))
    if not keys:
        raise ValueError("No shared scored issues")
    for key in keys:
        if len({(rows[key].chunks, rows[key].skipped) for rows in scores.values()}) != 1:
            raise ValueError("Chunk counts or skipped files differ")
    full = (all(state == "completed" for state in states)
            and ids["bm25"] == ids["dense"] == ids["hybrid"]
            and len(ids["bm25"]) == configs[0]["expected_count"]
            and all(item[-1] != "error" for item in ids["bm25"].values()))
    aligned = {name: [rows[key] for key in keys] for name, rows in scores.items()}
    return {
        "scope": "Frozen validation subset" if full else "Partial paired subset only",
        "runs": runs, "model": configs[1]["settings"]["model"],
        "manifest_sha256": configs[0]["manifest_sha256"], "expected": configs[0]["expected_count"],
        "paired": len(keys), "paired_ids": keys,
        "coverage": {name: {"saved": len(ids[name]), "scored": len(scores[name]),
                            "unpaired": len(scores[name]) - len(keys)} for name in runs},
        "metrics": {name: metrics(rows) for name, rows in aligned.items()},
        "bootstrap_seed": SEED, "bootstrap_draws": 2000 if full else 0,
        "intervals_95": {
            f"{b}_minus_{a}": paired_intervals(aligned[a], aligned[b])
            for a, b in combinations(runs, 2)
        } if full else {},
    }


def main() -> None:
    """Save a separate report so earlier partial comparisons remain inspectable."""
    parser = argparse.ArgumentParser(description=__doc__)
    for method in ("bm25", "dense", "hybrid"):
        parser.add_argument(f"--{method}", type=int, required=True)
    args = parser.parse_args()
    try:
        with connect() as conn:
            conn.execute("SET TRANSACTION ISOLATION LEVEL REPEATABLE READ, READ ONLY")
            result = compare(conn, args.bm25, args.dense, args.hybrid)
        REPORTS.mkdir(parents=True, exist_ok=True)
        path = REPORTS / f"retrieval-{args.bm25}-{args.dense}-{args.hybrid}-{uuid4().hex}.json"
        path.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n", encoding="utf-8")
        print(json.dumps({k: v for k, v in result.items() if k != "paired_ids"}, indent=2))
        print(f"Report: {path}")
    except psycopg.Error as error:
        parser.exit(1, f"Database read failed ({error.sqlstate or type(error).__name__}).\n")
    except (ValueError, OSError) as error:
        parser.exit(1, f"Stopped: {error}\n")


if __name__ == "__main__":
    main()
