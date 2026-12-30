"""Inspect one pre-fix training snapshot without extracting or running its files."""

import argparse
from io import BytesIO
from itertools import islice
import json
from pathlib import Path

import duckdb

from backend.ingest.github import GitHubError
from backend.ingest.snapshot import Snapshot, fetch_snapshot
from ml.data.split import Instance
from ml.data.training_pool import PILOT, prepare


def load_pilot(path: Path = PILOT) -> tuple[Instance, ...]:
    """Verify the full pilot once before using any repository or commit from it."""
    expected, _ = prepare()
    if path.read_bytes() != expected:
        raise ValueError("Training pilot differs from Step 8.1. Check the frozen inputs.")
    return tuple(Instance(**row) for row in json.loads(expected)["candidates"])


def load_snapshot(row: Instance) -> Snapshot:
    """Keep the benchmark's pre-fix revision even if the default branch moves."""
    snapshot = fetch_snapshot(row.repo, base_commit=row.base_commit)
    if snapshot.commit_sha != row.base_commit.lower():
        raise ValueError("Snapshot does not match the training base commit")
    return snapshot


def inspect_candidate(pilot: tuple[Instance, ...], index: int) -> dict[str, object]:
    """Inspect a position numbered from 1 without skipping empty repositories."""
    if not 1 <= index <= len(pilot):
        raise ValueError(f"Choose a pilot position from 1 to {len(pilot)}")
    row = pilot[index - 1]
    snapshot = load_snapshot(row)
    count = 0
    paths: list[str] = []
    preview: dict[str, object] | None = None
    # Exhaust the iterator even on cache hits so later ZIP errors stay visible.
    for name, data in snapshot.files():
        if not name.endswith(".py"):
            continue
        count += 1
        if len(paths) < 5:
            paths.append(name)
        if preview is None and data.strip():
            # Limit display only. Later patch checks need the untouched bytes.
            lines = (line.rstrip(b"\r\n")[:160] for line in islice(BytesIO(data), 8))
            preview = {
                "path": name,
                "lines": [
                    f"{number}: {line.decode('utf-8', errors='replace')}"
                    for number, line in enumerate(lines, 1)
                ],
            }
    return {
        "index": index,
        "instance_id": row.instance_id,
        "repo": row.repo,
        "base_commit": snapshot.commit_sha,
        "cached": snapshot.cached,
        "archive_bytes": snapshot.archive.stat().st_size,
        "python_files": count,
        "first_paths": paths,
        "preview": preview,
    }


def main() -> None:
    """Require an explicit position so inspection cannot start a batch download."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--index", type=int, required=True, help="Pilot position starting at 1")
    args = parser.parse_args()
    try:
        print(json.dumps(inspect_candidate(load_pilot(), args.index), indent=2))
    except (ValueError, GitHubError, OSError, duckdb.Error) as error:
        parser.exit(1, f"Snapshot inspection stopped: {error}\n")


if __name__ == "__main__":
    main()
