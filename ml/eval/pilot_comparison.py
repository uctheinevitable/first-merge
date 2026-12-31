"""Replay pretrained BGE and the selected pilot against the same Run 8 shortlist."""

from hashlib import file_digest
import json
from math import isclose
from time import perf_counter
from uuid import uuid4

import duckdb
import psycopg
import torch
import transformers

from backend.ingest.github import GitHubError
from backend.retrieve.reranker import Reranker, load_tokenizer
from database.connection import connect
from ml.eval.chunking import read_evidence
from ml.eval.pilot import REPORTS
from ml.eval.pilot_analysis import Replay, analyze
from ml.train.fit import RUNS
from ml.train.objective import TrainingConfig
from ml.train.pilot_report import review
from ml.train.runtime import training_model
from ml.train.validation_cache import RUN, ValidationIssue, load_validation


REPORT = REPORTS / "pilot-comparison.json"
BATCH_SIZE = 4


@torch.inference_mode()
def measure(
    ranker: Reranker, issues: tuple[ValidationIssue, ...], *, bf16: bool,
) -> dict[str, Replay]:
    """Warm each model once and synchronize CUDA before reading elapsed times."""
    results = {}
    with torch.autocast("cuda", dtype=torch.bfloat16, enabled=bf16):
        first = issues[0]
        ranker.rank(first.ranking.issue, first.passages, batch_size=BATCH_SIZE)
        for item in issues:
            ranking = item.ranking
            torch.cuda.synchronize()
            start = perf_counter()
            pairs = ranker.rank(ranking.issue, item.passages, batch_size=BATCH_SIZE)
            torch.cuda.synchronize()
            elapsed = (perf_counter() - start) * 1000
            results[ranking.instance.instance_id] = Replay(tuple(pairs), elapsed)
    return results


def compare() -> dict:
    """Load one GPU model, replacing its weights only after the pretrained pass."""
    summary = review()
    if summary["status"] not in {"completed", "early_stopped"} or not summary["best"]:
        raise ValueError("Finish the pilot and validation before comparison")
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required to replay the pilot")
    folder = RUNS / "pilot"
    identity = json.loads((folder / "progress.json").read_bytes())["identity"]
    issues, cache = load_validation()
    best = summary["best"]
    if (cache["validation_sha256"] != identity["validation"] or not issues
            or len(issues) != best["issues"]):
        raise ValueError("Validation cache differs from training")
    with connect() as conn:
        identities, evidence = read_evidence(conn, RUN)
    if len(identities) != cache["positions"]:
        raise ValueError("Run 8 coverage changed")
    path = folder / "best.pt"
    with path.open("rb") as stream:
        digest = file_digest(stream, "sha256").hexdigest()
    state = torch.load(path, weights_only=True, map_location="cpu", mmap=True)
    if state["identity"] != identity or state["best"] != best:
        raise ValueError("Selected checkpoint does not match the pilot")

    config = TrainingConfig(**identity["config"])
    model = training_model(config).eval()
    ranker = Reranker(load_tokenizer(), model)
    bf16 = identity["bf16"]
    print(f"Pretrained BGE on {len(issues)} issues", flush=True)
    pretrained = measure(ranker, issues, bf16=bf16)
    # The first autocast context has exited, so no cast of the old weights survives.
    model.load_state_dict(state["model"], strict=True)
    del state
    print(f"Selected BGE at update {best['step']} on the same issues", flush=True)
    tuned = measure(ranker, issues, bf16=bf16)
    results = analyze(issues, evidence, pretrained, tuned)
    observed = results["metrics"]["tuned"]["mrr"]
    if not isclose(observed, best["mrr"], rel_tol=0, abs_tol=1e-12):
        raise ValueError(f"Replayed MRR {observed} differs from selected MRR {best['mrr']}")
    return {
        "scope": "Frozen validation subset used for checkpoint selection",
        "run": RUN, "paired": len(issues), "candidates": cache["candidates"],
        "excluded": {k: row[3] for k, row in identities.items() if k not in evidence},
        "checkpoint_sha256": digest, "best": best, "training": identity,
        "replay": {"gpu": torch.cuda.get_device_name(), "torch": str(torch.__version__),
                   "cuda": torch.version.cuda, "transformers": transformers.__version__,
                   "batch_size": BATCH_SIZE, "bf16_autocast": bf16},
        "timing": "Saved Run 8 search plus measured warm reranking per issue. Combined times are estimates.",
        **results,
    }


def main() -> None:
    """Publish only complete, matched evidence. Keep issue details out of the terminal."""
    try:
        report = compare()
        REPORT.parent.mkdir(parents=True, exist_ok=True)
        partial = REPORT.with_suffix(f".{uuid4().hex}.tmp")
        try:
            partial.write_text(json.dumps(report, indent=2, allow_nan=False), encoding="utf-8")
            partial.replace(REPORT)
        finally:
            partial.unlink(missing_ok=True)
        for key in ("paired", "best", "metrics", "tuned_miss_flags"):
            print(key, json.dumps(report[key], indent=2))
        for name, result in report["comparisons"].items():
            print(name, result["transitions"], "95% intervals", result["intervals_95"])
        print(f"Report: {REPORT}")
    except psycopg.Error as error:
        raise SystemExit(f"Database read failed ({error.sqlstate or type(error).__name__})") from error
    except (OSError, ValueError, KeyError, TypeError, RuntimeError, GitHubError, duckdb.Error) as error:
        raise SystemExit(f"Comparison stopped: {error}") from error


if __name__ == "__main__":
    main()
