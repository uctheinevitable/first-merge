"""Preview one pilot issue's training groups without saving training data."""

import argparse
from dataclasses import asdict
import json

import duckdb

from backend.ingest.github import GitHubError
from ml.data.groups import TrainingGroup, build_groups
from ml.data.inspect_negatives import mine_position


def preview(group: TrainingGroup) -> dict[str, object]:
    """Expose labels for human inspection only. Shorten code only for display."""
    return {
        "target": group.target,
        "pairs": [{
            "position": i, "label": int(i == group.target),
            "path": chunk.path, "window": chunk.symbol,
            "start_line": chunk.start_line, "end_line": chunk.end_line,
            "preview": chunk.content[:120],
        } for i, chunk in enumerate(group.chunks)],
    }


def inspect_position(index: int) -> dict[str, object]:
    """Report complete groups or the reason this frozen issue was excluded."""
    case, issue, result = mine_position(index)
    groups = build_groups(case, issue, result) if result is not None else ()
    return {
        "index": index, **asdict(case.instance), "issue_preview": issue[:300],
        "reason": result.reason if result is not None else case.error or "no_existing_python_target",
        "group_count": len(groups),
        "pair_count": sum(len(group.chunks) for group in groups),
        "groups": [preview(group) for group in groups],
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--index", type=int, required=True, help="Pilot position starting at 1")
    args = parser.parse_args()
    try:
        print(json.dumps(inspect_position(args.index), indent=2))
    except (ValueError, GitHubError, OSError, duckdb.Error) as error:
        parser.exit(1, f"Group inspection stopped: {error}\n")


if __name__ == "__main__":
    main()
