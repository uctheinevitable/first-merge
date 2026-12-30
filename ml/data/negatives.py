"""Mine issue-level BM25 competitors for likely edit locations.

An untouched file can still explain the bug. These negatives describe the
historical repair, not a judgment that the code is irrelevant to a reader.
"""

from dataclasses import dataclass
from pathlib import Path
from tempfile import TemporaryDirectory
from uuid import UUID

from backend.index.bm25 import build_code_index
from backend.index.chunk_cache import cached_chunks
from backend.index.fixed_chunks import FixedChunks
from backend.index.python_chunks import PythonChunk, PythonSourceError
from backend.index.tokenizer import tokenize
from backend.ingest.snapshot import Snapshot
from backend.retrieve.bm25 import rank
from ml.data.history import Case
from ml.data.patch_mapping import MappingResult, map_case


NEGATIVES = 7


@dataclass(frozen=True)
class Negative:
    """Preserve the original one-based rank before removing edited files."""

    chunk: PythonChunk
    rank: int
    score: float


@dataclass(frozen=True)
class MiningResult:
    """Keep partial selections for inspection. Only complete sets can train."""

    mapping: MappingResult
    negatives: tuple[Negative, ...]
    indexed_windows: int
    skipped_files: tuple[str, ...]
    modified_hits: int
    duplicate_hits: int

    @property
    def reason(self) -> str | None:
        """Explain why an issue cannot supply a complete group."""
        if not self.mapping.positives:
            return "no_mappable_edits"
        if len(self.negatives) != NEGATIVES:
            return "insufficient_negatives"
        return None


def _rank_snapshot(
    snapshot: Snapshot, fixed: FixedChunks, issue: str, root: Path,
) -> tuple[dict[UUID, PythonChunk], list[tuple[UUID, float]], tuple[str, ...]]:
    """Match live path-plus-content indexing without passing labels into search."""
    chunks: dict[UUID, PythonChunk] = {}
    skipped: list[str] = []
    for path, data in snapshot.files():
        if not path.endswith(".py"):
            continue
        try:
            parsed = cached_chunks(
                snapshot.repository_id, snapshot.commit_sha, path, data,
                fixed=fixed, root=root / "chunks",
            )
        except PythonSourceError:
            skipped.append(path)
            continue
        for item in parsed.chunks:
            if not isinstance(item.source, PythonChunk) or item.chunk_id in chunks:
                raise ValueError("Expected unique Python windows in training snapshot")
            chunks[item.chunk_id] = item.source

    rows = [(key, f"{chunk.path}\n{chunk.content}") for key, chunk in sorted(chunks.items())]
    index = build_code_index(rows, root=root / "bm25")
    # Filtering only the first 50 could miss eligible hits below a large repair.
    hits = rank(index, tokenize(issue), limit=len(rows))
    return chunks, hits, tuple(skipped)


def mine(case: Case, snapshot: Snapshot, fixed: FixedChunks, issue: str) -> MiningResult:
    """Share seven distinct competitors across all positives of one verified case."""
    if not issue.strip():
        raise ValueError("Expected non-empty issue text")
    mapping = map_case(case, snapshot, fixed)
    if not mapping.positives:
        return MiningResult(mapping, (), 0, (), 0, 0)

    # The permanent ZIP cache is sufficient for replay. Avoid accumulating
    # hundreds of full repository indexes during the pilot.
    with TemporaryDirectory() as folder:
        chunks, hits, skipped = _rank_snapshot(snapshot, fixed, issue, Path(folder))

    # Original Git paths cover deletions, renames and files whose edits
    # could not be mapped. Never restrict this set to successful positives.
    modified = {change.path for change in case.changes}
    seen = {p.chunk.content for p in mapping.positives}
    selected: list[Negative] = []
    modified_hits = duplicate_hits = 0
    for position, (key, score) in enumerate(hits, 1):
        chunk = chunks[key]
        if chunk.path in modified:
            modified_hits += 1
            continue
        if chunk.content in seen:
            duplicate_hits += 1
            continue
        selected.append(Negative(chunk, position, score))
        seen.add(chunk.content)
        if len(selected) == NEGATIVES:
            break
    return MiningResult(mapping, tuple(selected), len(chunks), skipped, modified_hits, duplicate_hits)
