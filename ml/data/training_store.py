"""Immutable, checksummed issue records for resumable local training builds."""

from collections import Counter
from dataclasses import asdict, dataclass, field
from hashlib import sha256
import json
from pathlib import Path

from backend.index.fixed_chunks import VERSION
from ml.data.benchmarks import CACHE
from ml.data.history import Case
from ml.data.negatives import NEGATIVES, Negative
from ml.data.patch_mapping import Positive
from ml.data.split import freeze_manifest


# Increment the recipe when mapping, mining or group semantics change.
ROOT = CACHE.parent / "training" / "pilot-v1"
RECIPE = f"pilot-v1:{VERSION}:bm25:{NEGATIVES}:positive-first"


def encode(value: object) -> bytes:
    """Use deterministic JSON for checksums across Windows and Linux."""
    return json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()


@dataclass(frozen=True)
class Outcome:
    """One group per positive. Store shared negatives and issue text only once."""

    reason: str | None = None
    detail: str = ""
    issue: str = ""
    positives: tuple[Positive, ...] = ()
    negatives: tuple[Negative, ...] = ()
    mapping_skips: dict[str, int] = field(default_factory=dict)
    overlapping_edits: int = 0
    indexed_windows: int = 0
    skipped_files: tuple[str, ...] = ()
    archive: str = ""
    archive_bytes: int = 0


def save(
    path: Path, pilot: str, index: int, case: Case, outcome: Outcome, seconds: float,
) -> None:
    """Publish a complete record atomically. Never replace another worker's result."""
    record = {
        "recipe": RECIPE, "pilot": pilot, "index": index, "instance": asdict(case.instance),
        "target": 0, "seconds": seconds, **asdict(outcome),
    }
    envelope = {"sha256": sha256(encode(record)).hexdigest(), "record": record}
    freeze_manifest(encode(envelope) + b"\n", path)


@dataclass
class Progress:
    """Recompute totals from committed files so retries never inflate counts."""

    accepted: int = 0
    groups: int = 0
    excluded: Counter[str] = field(default_factory=Counter)
    archives: dict[str, int] = field(default_factory=dict)
    seconds: float = 0.0
    stored_bytes: int = 0
    digests: dict[int, str] = field(default_factory=dict)

    def read(self, path: Path, pilot: str, index: int, case: Case) -> dict:
        """Count a verified record and return its deterministic fields for analysis."""
        data = path.read_bytes()
        try:
            envelope = json.loads(data)
            row = envelope["record"]
            if (sha256(encode(row)).hexdigest() != envelope["sha256"]
                    or row["recipe"] != RECIPE or row["pilot"] != pilot
                    or row["index"] != index or row["instance"] != asdict(case.instance)
                    or row["target"] != 0):
                raise ValueError("record identity or checksum differs")
            reason = row["reason"]
            if reason is None:
                if not row["issue"].strip() or not row["positives"] or len(row["negatives"]) != NEGATIVES:
                    raise ValueError("incomplete group")
                self.accepted += 1
                self.groups += len(row["positives"])
            else:
                if not reason or row["positives"] or row["negatives"]:
                    raise ValueError("invalid exclusion")
                self.excluded[reason] += 1
            if row["archive"]:
                self.archives[row["archive"]] = row["archive_bytes"]
            self.seconds += row.pop("seconds")
            self.stored_bytes += len(data)
            # Wall time varies across runs. Keep it out of the dataset identity.
            self.digests[index] = sha256(encode(row)).hexdigest()
            return row
        except (KeyError, TypeError, ValueError, AttributeError) as error:
            raise ValueError(f"Invalid training checkpoint {path}: {error}") from error

    def report(self, total: int) -> dict[str, object]:
        """Report logical ZIP usage once per archive, including pre-existing cache hits."""
        done = len(self.digests)
        ordered = [self.digests[i] for i in sorted(self.digests)]
        return {
            "positions": total, "completed": done, "pending": total - done,
            "accepted_issues": self.accepted, "exclusions": dict(self.excluded),
            "groups": self.groups, "pairs": self.groups * (NEGATIVES + 1),
            "processing_seconds": round(self.seconds, 2), "record_bytes": self.stored_bytes,
            "referenced_zip_bytes": sum(self.archives.values()),
            "dataset_sha256": sha256(encode(ordered)).hexdigest() if done == total else None,
        }
