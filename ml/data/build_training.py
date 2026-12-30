"""Build the frozen training pilot sequentially, resuming by original position."""

import argparse
from collections.abc import Callable
from functools import cache
from hashlib import sha256
import json
from pathlib import Path
from time import perf_counter

import duckdb

from backend.index.fixed_chunks import FixedChunks
from backend.ingest.github import GitHubError, RateLimited
from backend.ingest.snapshot import SnapshotTooLarge
from ml.data.groups import build_groups
from ml.data.history import Case, SourceMismatch
from ml.data.leakage import audited_cases, check_groups
from ml.data.negatives import mine
from ml.data.training_pool import PILOT
from ml.data.training_snapshot import load_snapshot
from ml.data.training_store import ROOT, Outcome, Progress, save
from ml.eval.harness import issue_text


@cache
def windows() -> FixedChunks:
    """Load only the cached tokenizer, once and only when mining is needed."""
    from backend.index.embeddings import JinaEncoder

    return FixedChunks(JinaEncoder.load_tokenizer(offline=True))


def process(train: Path, case: Case) -> Outcome:
    """Exclude known data limitations. Let integrity and operational errors escape."""
    if case.error:
        return Outcome("patch_error", case.error)
    if not case.targets:
        return Outcome("no_python_target")
    try:
        snapshot = load_snapshot(case.instance)
    except SnapshotTooLarge as error:
        return Outcome("snapshot_limit", str(error))
    archive = f"{snapshot.repository_id}/{snapshot.commit_sha}.zip"
    size = snapshot.archive.stat().st_size
    issue = issue_text(train, case.instance)
    try:
        result = mine(case, snapshot, windows(), issue)
    except SourceMismatch as error:
        return Outcome("source_mismatch", str(error), archive=archive, archive_bytes=size)
    groups = build_groups(case, issue, result)
    if result.reason is None:
        check_groups(case, issue, groups)
    return Outcome(
        reason=result.reason, issue=issue if groups else "",
        positives=tuple(g.positive for g in groups),
        negatives=groups[0].negatives if groups else (),
        mapping_skips=dict(result.mapping.skipped),
        overlapping_edits=result.mapping.overlapping_edits,
        indexed_windows=result.indexed_windows, skipped_files=result.skipped_files,
        archive=archive, archive_bytes=size,
    )


def run(
    cases: list[Case], pilot: str, worker: Callable[[Case], Outcome], *,
    root: Path = ROOT, limit: int | None = None,
) -> dict[str, object]:
    """Verify existing records first. Zero is read-only, None processes all pending rows."""
    progress = Progress()
    pending: list[tuple[int, Case, Path]] = []
    for index, case in enumerate(cases, 1):
        path = root / f"{index:04d}.json"
        if path.is_file():
            progress.read(path, pilot, index, case)
        else:
            pending.append((index, case, path))

    errors: dict[int, str] = {}
    consecutive = 0
    for index, case, path in pending[:limit]:
        print(f"[{index}/{len(cases)}] {ascii(case.instance.instance_id)}", flush=True)
        start = perf_counter()
        try:
            outcome = worker(case)
        except RateLimited as error:
            # The GitHub client has already retried with backoff.
            errors[index] = str(error)
            break
        except GitHubError as error:
            errors[index] = str(error)
            print(f"Pending retry: {ascii(str(error))}", flush=True)
            consecutive += 1
            if consecutive >= 3:
                break
            continue
        consecutive = 0
        elapsed = perf_counter() - start
        save(path, pilot, index, case, outcome, elapsed)
        progress.read(path, pilot, index, case)
        label = outcome.reason or f"{len(outcome.positives)} groups"
        print(f"  {label} ({elapsed:.2f}s)", flush=True)

    report = progress.report(len(cases))
    report["retry_pending"] = errors
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--status", action="store_true", help="Verify saved records without GitHub")
    mode.add_argument("--limit", type=int, help="Attempt at most N pending positions")
    mode.add_argument("--all", action="store_true", help="Attempt all remaining positions")
    args = parser.parse_args()
    if args.limit is not None and args.limit < 1:
        parser.error("--limit must be positive")
    try:
        train, cases, _ = audited_cases()
        pilot = sha256(PILOT.read_bytes()).hexdigest()
        print(f"Training records: {ROOT}", flush=True)
        report = run(cases, pilot, lambda case: process(train, case),
                     limit=0 if args.status else args.limit)
        print(json.dumps(report, indent=2))
        if report["retry_pending"]:
            parser.exit(1, "Some positions remain pending. Retry after resolving GitHub errors.\n")
    except KeyboardInterrupt:
        parser.exit(130, "Stopped. Rerun to resume from saved positions.\n")
    except (OSError, ValueError, duckdb.Error) as error:
        parser.exit(1, f"Training build stopped: {error}\n")


if __name__ == "__main__":
    main()
