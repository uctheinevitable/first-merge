"""Join frozen instances to repair patches and verify their pre-fix source."""

import argparse
from collections import Counter
from dataclasses import dataclass
import json
from pathlib import Path

import duckdb

from backend.ingest.github import GitHubError
from backend.ingest.snapshot import Snapshot, fetch_snapshot
from ml.data.benchmarks import DATASETS, acquire
from ml.data.patches import Change, parse_patch
from ml.data.split import MANIFEST, Instance, Partition, build_split, manifest_bytes


@dataclass(frozen=True)
class Case:
    """Keep evaluation labels separate from the issue text used for retrieval."""

    instance: Instance
    changes: tuple[Change, ...]
    error: str | None = None

    @property
    def targets(self) -> tuple[Change, ...]:
        return tuple(change for change in self.changes if change.excluded is None)


def load_cases() -> list[Case]:
    """Join only frozen IDs to the repair patch. Test patches and hints stay unread."""
    split = build_split()
    if MANIFEST.read_bytes() != manifest_bytes(split):
        raise ValueError("The frozen split differs from Step 5.3. Check the dataset revisions.")
    path, _ = acquire(DATASETS[0])
    return cases_from_split(path, split)


def cases_from_split(path: Path, split: Partition) -> list[Case]:
    """Keep validation callers restricted to the frozen validation positions."""
    return cases_from_instances(path, split.validation)


def cases_from_instances(path: Path, instances: list[Instance]) -> list[Case]:
    """Keep the frozen order even when DuckDB returns records in a different order."""
    if not instances:
        return []
    with duckdb.connect(":memory:") as db:
        db.execute("CREATE TABLE selected(repo VARCHAR, instance_id VARCHAR, base_commit VARCHAR)")
        db.executemany("INSERT INTO selected VALUES (?, ?, ?)", [
            (row.repo, row.instance_id, row.base_commit) for row in instances
        ])
        records = db.execute("""
            SELECT repo, instance_id, base_commit, patch
            FROM read_parquet(?) JOIN selected USING (repo, instance_id, base_commit)
        """, [str(path)]).fetchall()
    patches = {Instance(repo, key, sha): patch for repo, key, sha, patch in records}
    if len(records) != len(instances) or len(patches) != len(instances) or set(patches) != set(instances):
        raise ValueError("Expected one patch per frozen instance")
    cases: list[Case] = []
    for row in instances:
        try:
            cases.append(Case(row, tuple(parse_patch(patches[row]))))
        except ValueError as error:
            # Preserve the denominator when an unsupported diff cannot be scored.
            cases.append(Case(row, (), str(error)))
    return cases


def summarize(cases: list[Case]) -> dict[str, object]:
    """Count file exclusions separately from issues with no remaining Python target."""
    return {
        "validation_instances": len(cases),
        "with_python_targets": sum(bool(case.targets) for case in cases),
        "no_python_target": sum(not case.targets and not case.error for case in cases),
        "patch_errors": dict(Counter(case.error for case in cases if case.error)),
        "excluded_files": dict(Counter(
            change.excluded for case in cases for change in case.changes if change.excluded
        )),
    }


class SourceMismatch(ValueError):
    """The repair's original coordinates cannot be verified at the pinned revision."""


def verify(case: Case, snapshot: Snapshot) -> list[dict[str, object]]:
    """Compare old lines and context with ZIP bytes without importing repository code."""
    return verified_sources(case, snapshot)[1]


def verified_sources(
    case: Case, snapshot: Snapshot,
) -> tuple[dict[str, bytes], list[dict[str, object]]]:
    """Return the same bytes checked against every target, avoiding a second ZIP scan."""
    if snapshot.commit_sha != case.instance.base_commit.lower():
        raise ValueError("Wrong historical snapshot")
    if not case.targets:
        raise ValueError(case.error or "No existing Python file to verify")
    wanted = {change.path for change in case.targets}
    files = {name: data for name, data in snapshot.files() if name in wanted}
    results: list[dict[str, object]] = []
    for change in case.targets:
        if change.path not in files:
            raise SourceMismatch(f"Missing original file {change.path!r}")
        lines = files[change.path].replace(b"\r\n", b"\n").split(b"\n")
        if lines[-1] == b"":
            lines.pop()
        for number, text in change.original:
            if number > len(lines) or lines[number - 1] != text.encode("utf-8"):
                raise SourceMismatch(f"Old text mismatch at {change.path!r} line {number}")
        if any(anchor > len(lines) for anchor in change.inserted_after):
            raise SourceMismatch(f"Insertion outside {change.path!r}")
        results.append({
            "path": change.path, "original_lines": len(lines),
            "old_lines_checked": len(change.original), "removed_lines": change.removed,
            "insertions_after": change.inserted_after,
        })
    return files, results


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    choice = parser.add_mutually_exclusive_group()
    choice.add_argument("--index", type=int, help="Verify one frozen position, numbered from 1")
    choice.add_argument("--first", action="store_true", help="Verify the first Python target")
    args = parser.parse_args()
    try:
        cases = load_cases()
        print(json.dumps(summarize(cases), indent=2))
        if args.first:
            args.index = next((i for i, case in enumerate(cases, 1) if case.targets), None)
            if args.index is None:
                raise ValueError("No Python targets found")
        if args.index is None:
            for index, case in enumerate(cases, 1):
                label = case.error or [item.path for item in case.targets] or "No Python target"
                print(index, json.dumps([case.instance.instance_id, label]))
            return
        if not 1 <= args.index <= len(cases):
            raise ValueError("Index outside the frozen validation sample")
        case = cases[args.index - 1]
        if not case.targets:
            raise ValueError(case.error or "No existing Python file to verify")
        row = case.instance
        snapshot = fetch_snapshot(row.repo, base_commit=row.base_commit)
        print(json.dumps({
            "index": args.index, "instance_id": row.instance_id, "base_commit": snapshot.commit_sha,
            "cached": snapshot.cached, "archive_bytes": snapshot.archive.stat().st_size,
            "verified_files": verify(case, snapshot),
        }, indent=2))
    except (ValueError, GitHubError, OSError, duckdb.Error) as error:
        parser.exit(1, f"Inspection stopped: {error}\n")


if __name__ == "__main__":
    main()
