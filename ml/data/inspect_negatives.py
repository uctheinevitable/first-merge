"""Inspect BM25 hard negatives for one frozen training position."""

import argparse
from dataclasses import asdict
import json
from pathlib import Path

import duckdb

from backend.index.fixed_chunks import FixedChunks
from backend.ingest.github import GitHubError
from ml.data.benchmarks import DATASETS, acquire
from ml.data.history import Case, cases_from_instances
from ml.data.negatives import NEGATIVES, MiningResult, mine
from ml.data.training_snapshot import load_pilot, load_snapshot
from ml.eval.harness import issue_text


def mine_position(index: int) -> tuple[Case, str, MiningResult | None]:
    """Keep the full issue and mined windows together for both training previews."""
    pilot = load_pilot()
    if not 1 <= index <= len(pilot):
        raise ValueError(f"Choose a pilot position from 1 to {len(pilot)}")
    row = pilot[index - 1]
    path, _ = acquire(DATASETS[0])
    case, = cases_from_instances(path, [row])
    return mine_case(path, case)


def mine_case(path: Path, case: Case) -> tuple[Case, str, MiningResult | None]:
    """Inspect a previously joined case without recomputing the entire pilot."""
    if case.error or not case.targets:
        return case, "", None

    from backend.index.embeddings import JinaEncoder

    issue = issue_text(path, case.instance)
    fixed = FixedChunks(JinaEncoder.load_tokenizer(offline=True))
    return case, issue, mine(case, load_snapshot(case.instance), fixed, issue)


def inspect_position(index: int) -> dict[str, object]:
    """Return reviewable citations and raw BM25 scores without exporting source files."""
    case, issue, result = mine_position(index)
    report: dict[str, object] = {
        "index": index, **asdict(case.instance), "required": NEGATIVES,
        "modified_paths": sorted({c.path for c in case.changes}),
        "positive_windows": 0, "negatives": [], "eligible": False,
    }
    if result is None:
        report["reason"] = case.error or "no_existing_python_target"
        return report
    report.update(
        issue_preview=issue[:300],
        positive_windows=len(result.mapping.positives),
        mapping_skips=dict(result.mapping.skipped),
        indexed_windows=result.indexed_windows,
        skipped_files=list(result.skipped_files),
        filtered_modified=result.modified_hits,
        filtered_duplicates=result.duplicate_hits,
        eligible=result.reason is None,
        reason=result.reason,
        negatives=[{
            "rank": hit.rank, "score": hit.score, "path": hit.chunk.path,
            "window": hit.chunk.symbol, "start_line": hit.chunk.start_line,
            "end_line": hit.chunk.end_line, "preview": hit.chunk.content[:120],
        } for hit in result.negatives],
    )
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--index", type=int, required=True, help="Pilot position starting at 1")
    args = parser.parse_args()
    try:
        print(json.dumps(inspect_position(args.index), indent=2))
    except (ValueError, GitHubError, OSError, duckdb.Error) as error:
        parser.exit(1, f"Mining stopped: {error}\n")


if __name__ == "__main__":
    main()
