"""Read-only, variable-length BGE pairs in verified pilot order."""

from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass
from hashlib import sha256
from math import ceil
from mmap import ACCESS_READ, mmap
from pathlib import Path
from struct import Struct, pack, unpack_from
from tempfile import NamedTemporaryFile

import duckdb
import tokenizers
import transformers

from backend.retrieve import reranker as bge
from ml.data.negatives import NEGATIVES
from ml.data.training_store import ROOT, encode
from ml.train.dataset import Pilot, load_pilot


CACHE = ROOT.parent / "bge-tokens"
WIDTH = NEGATIVES + 1
# Each slot stores length, issue omissions, code omissions, then uint32 IDs.
# All integers are little-endian. The final digest covers header and records.
SLOT = Struct("<HII")
DIGEST = sha256().digest_size


def _header(pilot: Pilot) -> bytes:
    """Changing the tokenizer stack or selection creates a separate cache."""
    return encode({
        "format": 1, "dataset": pilot.dataset_sha256, "selection": pilot.selection_sha256,
        "model": bge.MODEL, "revision": bge.REVISION, "max_length": bge.MAX_TOKENS,
        "truncation": bge.TRUNCATION, "width": WIDTH, "groups": len(pilot.groups),
        "transformers": transformers.__version__, "tokenizers": tokenizers.__version__,
    }) + b"\n"


def _records(pilot: Pilot) -> Iterator[bytes]:
    """Reuse shared negatives within one position without retaining the whole corpus."""
    tokenizer = bge.load_tokenizer()
    previous: tuple[int, str] | None = None
    saved: dict[str, bytes] = {}
    issue_size = 0
    for group in pilot.groups:
        if len(group.pairs) != WIDTH:
            raise ValueError("Incomplete training group")
        issue = group.pairs[0][0]
        if any(text != issue for text, _ in group.pairs):
            raise ValueError("Mixed issues in training group")
        key = (group.position, issue)
        if key != previous:
            previous = key
            issue_size = bge.token_count(tokenizer, issue)
            saved.clear()
        missing = [code for _, code in group.pairs if code not in saved]
        if missing:
            batch = bge.encode_pairs(tokenizer, issue, missing, padded=False)
            for i, (code, ids) in enumerate(zip(missing, batch["input_ids"], strict=True)):
                sides = batch.sequence_ids(i)
                left = issue_size - sides.count(0)
                right = bge.token_count(tokenizer, code) - sides.count(1)
                if not 0 < len(ids) <= bge.MAX_TOKENS or len(sides) != len(ids) or min(left, right) < 0:
                    raise ValueError("Invalid BGE token accounting")
                saved[code] = SLOT.pack(len(ids), left, right) + pack(f"<{len(ids)}I", *ids)
        for _, code in group.pairs:
            yield saved[code]


def _build(path: Path, header: bytes, pilot: Pilot) -> None:
    """Publish only a complete file. Close the temporary handle before Windows rename."""
    digest = sha256(header)
    output = NamedTemporaryFile(dir=path.parent, delete=False)
    temp = Path(output.name)
    try:
        with output:
            output.write(header)
            for record in _records(pilot):
                output.write(record)
                digest.update(record)
            output.write(digest.digest())
        temp.replace(path)
    finally:
        temp.unlink(missing_ok=True)


@dataclass(frozen=True, slots=True)
class Slot:
    """Offset addresses the first token, after the per-pair counters."""

    offset: int
    length: int
    issue_omitted: int
    code_omitted: int


def _index(data: mmap, header: bytes, count: int) -> tuple[Slot, ...]:
    """Check identity and integrity before trusting any variable-length offsets."""
    end = len(data) - DIGEST
    with memoryview(data)[:end] as body:
        if data[:len(header)] != header or sha256(body).digest() != data[end:]:
            raise ValueError("Token cache header or checksum mismatch")
    cursor = len(header)
    slots = []
    for _ in range(count):
        if cursor + SLOT.size > end:
            raise ValueError("Missing token record")
        length, issue, code = SLOT.unpack_from(data, cursor)
        cursor += SLOT.size
        if not 1 <= length <= bge.MAX_TOKENS or cursor + 4 * length > end:
            raise ValueError("Invalid token record length")
        slots.append(Slot(cursor, length, issue, code))
        cursor += 4 * length
    if cursor != end:
        raise ValueError("Unexpected trailing token records")
    return tuple(slots)


@dataclass(frozen=True, slots=True)
class TokenCache:
    """Use inside open_cache. Group indices align with Pilot.groups and start at zero."""

    path: Path
    hit: bool
    slots: tuple[Slot, ...]
    _data: mmap

    def group(self, index: int) -> tuple[tuple[int, ...], ...]:
        """Copy only one unpadded group. Its first sequence is the positive."""
        if not 0 <= index < len(self.slots) // WIDTH:
            raise IndexError(index)
        return tuple(
            unpack_from(f"<{slot.length}I", self._data, slot.offset)
            for slot in self.slots[index * WIDTH:(index + 1) * WIDTH]
        )

    def summary(self) -> dict[str, int | bool | str]:
        """Report pair-slot counts, including repeated negatives and special tokens."""
        lengths = sorted(slot.length for slot in self.slots)
        return {
            "cache_hit": self.hit, "file": self.path.name, "bytes": len(self._data),
            "groups": len(lengths) // WIDTH, "pair_slots": len(lengths),
            "min_tokens": lengths[0], "p50_tokens": lengths[(len(lengths) - 1) // 2],
            "p95_tokens": lengths[ceil(.95 * len(lengths)) - 1], "max_tokens": lengths[-1],
            "issue_truncated_pairs": sum(s.issue_omitted > 0 for s in self.slots),
            "code_truncated_pairs": sum(s.code_omitted > 0 for s in self.slots),
            "issue_tokens_omitted": sum(s.issue_omitted for s in self.slots),
            "code_tokens_omitted": sum(s.code_omitted for s in self.slots),
        }


@contextmanager
def open_cache(pilot: Pilot, directory: Path = CACHE) -> Iterator[TokenCache]:
    """Build on a miss. Refuse damaged files so a cache hit never hides corruption."""
    if not pilot.groups:
        raise ValueError("Empty training pilot")
    header = _header(pilot)
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / (sha256(header).hexdigest() + ".bin")
    hit = path.exists()
    if not hit:
        _build(path, header, pilot)
    with path.open("rb") as stream:
        if path.stat().st_size < len(header) + DIGEST:
            raise ValueError(f"Incomplete token cache: {path}")
        with mmap(stream.fileno(), 0, access=ACCESS_READ) as data:
            slots = _index(data, header, len(pilot.groups) * WIDTH)
            yield TokenCache(path, hit, slots, data)


if __name__ == "__main__":
    import json

    try:
        with open_cache(load_pilot()) as cache:
            print(json.dumps(cache.summary(), indent=2))
    except (OSError, ValueError, KeyError, TypeError, duckdb.Error) as error:
        raise SystemExit(f"Token cache stopped: {error}") from error
