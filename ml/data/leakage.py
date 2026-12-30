"""Audit the frozen pilot and optionally check one issue's generated groups."""

import argparse
import json
from math import isfinite
from pathlib import Path

import duckdb

from backend.ingest.github import GitHubError
from ml.data.audit import Key, Split, read_split
from ml.data.benchmarks import DATASETS, cached_split
from ml.data.groups import TrainingGroup, build_groups
from ml.data.history import Case, cases_from_instances, summarize
from ml.data.negatives import NEGATIVES
from ml.data.split import MANIFEST, Instance
from ml.data.training_snapshot import load_pilot


def _key(row: Instance) -> Key:
    return row.repo.strip().casefold(), row.instance_id.strip().casefold()


def audit_split(
    pilot: tuple[Instance, ...], validation: tuple[Instance, ...], train: Split, test: Split,
) -> dict[str, int]:
    """Use Step 5's repository-scoped identity and normalized text fingerprints.

    Repeated prose within training can be a template. Report extra occurrences
    without silently dropping or replacing any frozen pilot positions.
    """
    keys = [_key(row) for row in pilot]
    held = {_key(row) for row in validation}
    if not keys or not held or not test.texts:
        raise ValueError("Missing pilot or held-out split")
    if train.rows != len(train.texts) or any(
        key in train.missing_text or len(train.texts.get(key, ())) != 1
        for key in set(keys) | held
    ):
        raise ValueError("Missing or ambiguous SWE-bench issue identity or text")

    repos = {repo for repo, _ in keys}
    fingerprints = [(repo, next(iter(train.texts[repo, key]))) for repo, key in keys]
    counts = {
        "pilot_candidates": len(keys),
        "pilot_repositories": len(repos),
        "duplicate_ids": len(keys) - len(set(keys)),
        "repeated_text_extra_rows": len(fingerprints) - len(set(fingerprints)),
    }
    for name, other in (("validation", {k: train.texts[k] for k in held}), ("test", test.texts)):
        texts = {(repo, digest) for (repo, _), hashes in other.items() for digest in hashes}
        counts[f"{name}_shared_repositories"] = len(repos & {repo for repo, _ in other})
        counts[f"{name}_matching_ids"] = sum(key in other for key in keys)
        counts[f"{name}_matching_text"] = sum(item in texts for item in fingerprints)
    return counts


def check_groups(
    case: Case, statement: str, groups: tuple[TrainingGroup, ...],
) -> None:
    """Check final pair text against the original statement and pre-fix windows.

    Reusing competitors across different positives is intentional. Repeating
    a positive within this issue would silently give it extra training weight.
    """
    if not groups or not statement.strip() or case.error:
        raise ValueError("Expected a usable case and complete training groups")
    modified = {c.path for c in case.changes}
    targets = {c.path for c in case.targets}
    seen: set[tuple[str, str]] = set()
    for group in groups:
        if group.instance != case.instance or group.issue != statement:
            raise ValueError("Training identity or issue text mismatch")
        if group.target != 0 or len(group.negatives) != NEGATIVES:
            raise ValueError("Invalid target or group size")
        positive = group.positive.chunk
        key = (positive.path, positive.symbol)
        if key in seen or positive.path not in targets:
            raise ValueError("Duplicate or unmodified positive")
        seen.add(key)
        if group.negatives != groups[0].negatives:
            raise ValueError("Inconsistent competitors across groups")
        previous_rank, previous_score = 0, float("inf")
        for hit in group.negatives:
            if hit.chunk.path in modified:
                raise ValueError("Modified file used as a negative")
            if (hit.rank <= previous_rank or not isfinite(hit.score)
                    or not 0 < hit.score <= previous_score):
                raise ValueError("Invalid BM25 rank or score")
            previous_rank, previous_score = hit.rank, hit.score
        chunks = group.chunks
        if (len({(c.path, c.symbol) for c in chunks}) != len(chunks)
                or len({c.content for c in chunks}) != len(chunks)):
            raise ValueError("Repeated window or code in group")
        if any(c.commit_sha != case.instance.base_commit.lower() for c in chunks):
            raise ValueError("Mixed snapshot commits")
        if group.pairs() != tuple((statement, f"{c.path}\n{c.content}") for c in chunks):
            raise ValueError("Unexpected text in model inputs")


def audited_cases() -> tuple[Path, list[Case], dict[str, int]]:
    """Share the mandatory split checks between inspection and generation."""
    train, test = (cached_split(source) for source in DATASETS)
    pilot = load_pilot()
    # load_pilot reproduces and byte-checks both manifests against pinned data.
    validation = tuple(Instance(**row) for row in json.loads(MANIFEST.read_bytes())["validation"])
    counts = audit_split(pilot, validation, read_split(train), read_split(test))
    if counts["duplicate_ids"] or any(
        value for key, value in counts.items() if key.startswith(("validation_", "test_"))
    ):
        raise ValueError(f"Pilot overlap or duplicate IDs: {json.dumps(counts)}")
    return train, cases_from_instances(train, list(pilot)), counts


def inspect_pilot(index: int | None = None) -> dict[str, object]:
    """Check all manifests and repair patches before any optional GitHub request."""
    train, cases, counts = audited_cases()
    if index is not None and not 1 <= index <= len(cases):
        raise ValueError(f"Choose a pilot position from 1 to {len(cases)}")
    patches = summarize(cases)
    patches["pilot_instances"] = patches.pop("validation_instances")
    patches["excluded_issues"] = sum(bool(c.error) or not c.targets for c in cases)
    report: dict[str, object] = {"split": counts, "patches": patches}
    if index is None:
        return report

    from ml.data.inspect_negatives import mine_case
    from ml.eval.harness import issue_text

    case, issue, result = mine_case(train, cases[index - 1])
    groups = build_groups(case, issue, result) if result else ()
    reason = result.reason if result else case.error or "no_existing_python_target"
    if reason is None:
        check_groups(case, issue_text(train, case.instance), groups)
    report["sample"] = {
        "index": index, "instance_id": case.instance.instance_id,
        "groups_checked": len(groups), "pairs_checked": sum(len(g.chunks) for g in groups),
        "excluded_reason": reason,
    }
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--index", type=int, help="Also check groups for one pilot position")
    args = parser.parse_args()
    try:
        print(json.dumps(inspect_pilot(args.index), indent=2))
    except (ValueError, GitHubError, OSError, duckdb.Error) as error:
        parser.exit(1, f"Audit stopped: {error}\n")


if __name__ == "__main__":
    main()
