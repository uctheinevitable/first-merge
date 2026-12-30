"""Label pre-fix retrieval windows from verified old-side patch coordinates."""

from bisect import bisect_left, bisect_right
from collections import Counter, defaultdict
from dataclasses import dataclass

from backend.index.fixed_chunks import FixedChunks
from backend.index.python_chunks import PythonChunk, PythonSourceError, chunk_python
from backend.ingest.snapshot import Snapshot
from ml.data.history import Case, verified_sources
from ml.data.patches import Change


@dataclass(frozen=True)
class Edit:
    """An inclusive old-line range. An insertion spans both sides of its gap."""

    start: int
    end: int
    scope: str
    scope_start: int


@dataclass(frozen=True)
class Positive:
    """One distinct retrieval input, retaining evidence for all affected symbols."""

    chunk: PythonChunk
    edits: tuple[Edit, ...]


@dataclass(frozen=True)
class MappingResult:
    """Counts distinguish skipped files or edits from issues with no positives."""

    positives: tuple[Positive, ...]
    skipped: Counter[str]
    overlapping_edits: int


def _edits(
    change: Change, sha: str, data: bytes, skipped: Counter[str],
) -> list[Edit]:
    removed = set(change.removed)
    # A replacement already identifies the original line. Its added text
    # must not create a second label or spill into the following function.
    gaps = set(change.inserted_after) - removed
    spans = [(n, n) for n in removed] + [(n, n + 1) for n in gaps]
    if not spans:
        skipped["no_line_edits"] += 1
        return []

    lines = data.split(b"\n")
    if lines[-1] == b"":
        lines.pop()
    points = sorted({n for span in spans for n in span})
    scopes = dict.fromkeys(points, ("<module>", 1))
    # The AST walker yields parents before children. Only retain scope
    # information at edited positions, including decorators and deletions.
    for node in chunk_python(change.path, sha, data):
        lo = bisect_left(points, node.start_line)
        hi = bisect_right(points, node.end_line)
        for n in points[lo:hi]:
            scopes[n] = (node.symbol, node.start_line)

    edits = []
    for start, end in sorted(spans):
        if start != end and (
            start < 1 or end > len(lines) or scopes[start] != scopes[end]
            or not lines[start - 1].strip() or not lines[end - 1].strip()
        ):
            skipped["ambiguous_insertion"] += 1
            continue
        edits.append(Edit(start, end, *scopes[start]))
    return edits


def map_file(change: Change, sha: str, data: bytes, fixed: FixedChunks) -> MappingResult:
    """Map a verified original file. Never use added text to build model inputs."""
    skipped: Counter[str] = Counter()
    if change.excluded:
        return MappingResult((), Counter({change.excluded: 1}), 0)
    try:
        edits = _edits(change, sha, data, skipped)
        windows = list(fixed(change.path, sha, data)) if edits else []
    except PythonSourceError:
        return MappingResult((), Counter({"unparseable_source": 1}), 0)

    # Window ends and starts are monotone, even when one long line fills
    # several windows. Require both sides of an insertion in the same input.
    starts = [w.start_line for w in windows]
    ends = [w.end_line for w in windows]
    grouped: dict[int, list[Edit]] = defaultdict(list)
    overlap = 0
    for edit in edits:
        left = bisect_left(ends, edit.end)
        right = bisect_right(starts, edit.start)
        if left >= right:
            skipped["no_covering_window"] += 1
            continue
        overlap += int(right - left > 1)
        # Prefer more surrounding lines on the shorter side. On a tie,
        # max keeps the first window in token order.
        best = max(range(left, right), key=lambda i: min(
            edit.start - starts[i], ends[i] - edit.end,
        ))
        grouped[best].append(edit)
    positives = tuple(Positive(windows[i], tuple(grouped[i])) for i in sorted(grouped))
    return MappingResult(positives, skipped, overlap)


def map_case(case: Case, snapshot: Snapshot, fixed: FixedChunks) -> MappingResult:
    """Fail on any source mismatch before returning even one training label."""
    files, _ = verified_sources(case, snapshot)
    skipped = Counter(c.excluded for c in case.changes if c.excluded is not None)
    positives: list[Positive] = []
    overlap = 0
    seen: set[str] = set()
    for change in case.targets:
        if change.path in seen:
            raise ValueError(f"Duplicate patch target: {change.path!r}")
        seen.add(change.path)
        result = map_file(change, snapshot.commit_sha, files[change.path], fixed)
        positives.extend(result.positives)
        skipped.update(result.skipped)
        overlap += result.overlapping_edits
    return MappingResult(tuple(positives), skipped, overlap)
