"""Check saved BM25 evidence or replay all scored issues from local archives."""

import argparse
from hashlib import sha256
import json
from math import isclose
from pathlib import Path
from tempfile import TemporaryDirectory

import duckdb
import psycopg

from backend.ingest.github import GitHubError
from backend.ingest.snapshot import ROOT, Snapshot
from database.connection import connect
from database.queries.evaluation import Prediction
from ml.data.benchmarks import DATASETS, cached_split
from ml.data.history import Case, cases_from_split, verify
from ml.data.split import MANIFEST, manifest_bytes, partition
from ml.eval.baseline import REPORTS, configuration
from ml.eval.evidence import check_run
from ml.eval.harness import issue_text, measure
from ml.eval.report import report


def cached_snapshot(case: Case, root: Path = ROOT) -> Snapshot:
    """Recover the numeric repository ID used to construct stable chunk UUIDs."""
    commit = case.instance.base_commit.lower()
    matches = [path for path in root.glob(f"*/{commit}.zip")
               if path.parent.name.isdecimal() and path.is_file()]
    if len(matches) != 1:
        raise ValueError(f"Expected one cached ZIP for {case.instance.instance_id}, found {len(matches)}")
    archive = matches[0]
    return Snapshot(int(archive.parent.name), commit, archive, True)


def compare_ranking(
    key: str, expected: tuple[Prediction, ...], actual: tuple[Prediction, ...],
) -> None:
    """Allow floating-point roundoff only. Rank, identity and citation must match exactly."""
    if len(expected) != len(actual):
        raise ValueError(f"Prediction count changed for {key}")
    for position, (old, new) in enumerate(zip(expected, actual, strict=True), 1):
        if (old.chunk_id, old.path, old.start_line, old.end_line) != (
            new.chunk_id, new.path, new.start_line, new.end_line
        ) or not isclose(old.score, new.score, rel_tol=1e-6, abs_tol=1e-9):
            raise ValueError(f"BM25 replay differs for {key} at rank {position}")


def replay(
    cases: list[Case], texts: dict[str, str], rankings: dict[str, tuple[Prediction, ...]],
) -> None:
    """Preflight every ZIP before spending time rebuilding the first index."""
    selected = [(case, cached_snapshot(case)) for case in cases if case.instance.instance_id in rankings]
    if not selected:
        raise ValueError("No scored issues to replay")
    with TemporaryDirectory(dir=REPORTS) as folder, connect(testing=True) as scratch:
        for number, (case, snapshot) in enumerate(selected, 1):
            key = case.instance.instance_id
            print(f"[{number}/{len(selected)}] {key!r}", flush=True)
            verify(case, snapshot)
            fresh = measure(scratch, case.instance, snapshot, texts[key], root=Path(folder))
            compare_ranking(key, rankings[key], fresh.predictions)
    print(f"Replay matched all {len(selected)} scored rankings and citations.")


def check(run: int, *, rebuild: bool = False) -> None:
    """Rebuild the sample in memory and compare it with the original experiment."""
    train, test = (cached_split(source) for source in DATASETS)
    split = partition(train, test)
    manifest = manifest_bytes(split)
    if MANIFEST.read_bytes() != manifest:
        raise ValueError("Regenerated split differs from the frozen manifest")
    cases = cases_from_split(train, split)
    texts = {case.instance.instance_id: issue_text(train, case.instance) for case in cases}
    config = configuration(texts, sha256(manifest).hexdigest())
    with connect() as conn:
        conn.read_only = True
        rankings = check_run(conn, run, cases, config)
        summary = report(conn, run)
    exported = REPORTS / f"baseline-{run}.json"
    if json.loads(exported.read_text(encoding="utf-8")) != summary:
        raise ValueError("Saved JSON differs from the PostgreSQL report")
    print(f"Run {run}: regenerated manifest {config['manifest_sha256']}")
    print(f"Verified {len(cases)} outcomes, {len(rankings)} scored rankings and the saved report.")
    print(json.dumps(summary["scored_metrics"], indent=2))
    if rebuild:
        replay(cases, texts, rankings)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=int, required=True, help="Completed BM25 validation run ID")
    parser.add_argument("--replay", action="store_true", help="Also rebuild every scored ranking offline")
    args = parser.parse_args()
    try:
        check(args.run, rebuild=args.replay)
    except psycopg.Error as error:
        parser.exit(1, f"PostgreSQL verification failed ({error.sqlstate or type(error).__name__}).\n")
    except (GitHubError, OSError, ValueError, duckdb.Error) as error:
        parser.exit(1, f"Verification stopped: {error}\n")


if __name__ == "__main__":
    main()
