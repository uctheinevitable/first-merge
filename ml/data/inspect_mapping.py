"""Inspect training labels at one frozen position without running a model."""

import argparse
from collections import Counter
from dataclasses import asdict
import json

import duckdb

from backend.index.fixed_chunks import FixedChunks, VERSION
from backend.ingest.github import GitHubError
from ml.data.benchmarks import DATASETS, acquire
from ml.data.history import Case, cases_from_instances
from ml.data.patch_mapping import map_case
from ml.data.training_snapshot import load_pilot, load_snapshot


def inspect_case(case: Case, index: int) -> dict[str, object]:
    """Keep exclusions visible and avoid fetching an archive for unusable patches."""
    report: dict[str, object] = {
        "index": index, **asdict(case.instance), "chunker": VERSION,
        "issues_inspected": 1, "issues_excluded": 1, "positive_windows": 0,
        "positives": [], "overlapping_edits": 0,
        "skipped": dict(Counter(c.excluded for c in case.changes if c.excluded)),
    }
    if case.error or not case.targets:
        report["reason"] = case.error or "no_existing_python_target"
        return report

    from backend.index.embeddings import JinaEncoder

    snapshot = load_snapshot(case.instance)
    result = map_case(case, snapshot, FixedChunks(JinaEncoder.load_tokenizer(offline=True)))
    report.update(
        issues_excluded=int(not result.positives),
        positive_windows=len(result.positives),
        overlapping_edits=result.overlapping_edits,
        skipped=dict(result.skipped),
        positives=[{
            "path": p.chunk.path, "window": p.chunk.symbol,
            "start_line": p.chunk.start_line, "end_line": p.chunk.end_line,
            "edits": [asdict(edit) for edit in p.edits],
        } for p in result.positives],
    )
    if not result.positives:
        report["reason"] = "no_mappable_edits"
    return report


def inspect_position(index: int) -> dict[str, object]:
    """Join only the requested pilot row to the SWE-bench repair patch."""
    pilot = load_pilot()
    if not 1 <= index <= len(pilot):
        raise ValueError(f"Choose a pilot position from 1 to {len(pilot)}")
    path, _ = acquire(DATASETS[0])
    case, = cases_from_instances(path, [pilot[index - 1]])
    return inspect_case(case, index)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--index", type=int, required=True, help="Pilot position starting at 1")
    args = parser.parse_args()
    try:
        print(json.dumps(inspect_position(args.index), indent=2))
    except (ValueError, GitHubError, OSError, duckdb.Error) as error:
        parser.exit(1, f"Mapping stopped: {error}\n")


if __name__ == "__main__":
    main()
