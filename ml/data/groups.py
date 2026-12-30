"""Build one complete reranker group per distinct pre-fix positive window."""

from dataclasses import dataclass
from typing import ClassVar

from backend.index.python_chunks import PythonChunk
from ml.data.history import Case
from ml.data.negatives import MiningResult, Negative
from ml.data.patch_mapping import Positive
from ml.data.split import Instance


@dataclass(frozen=True, slots=True)
class TrainingGroup:
    """The target is the positive's zero-based position in the list of scores.

    The cross-encoder scores each pair independently. Candidate order is
    only used to align the scores with the target for groupwise loss.
    """

    instance: Instance
    issue: str
    positive: Positive
    negatives: tuple[Negative, ...]
    target: ClassVar[int] = 0

    @property
    def chunks(self) -> tuple[PythonChunk, ...]:
        """Preserve BM25 order after the positive, including same-file windows."""
        return (self.positive.chunk, *(hit.chunk for hit in self.negatives))

    def pairs(self) -> tuple[tuple[str, str], ...]:
        """Match Step 7's full issue and passage format. Tokenization comes later."""
        return tuple((self.issue, f"{c.path}\n{c.content}") for c in self.chunks)


def build_groups(case: Case, issue: str, result: MiningResult) -> tuple[TrainingGroup, ...]:
    """Skip ineligible issues as a unit. Reject contradictory mining evidence.

    Callers retain the original mining result for exclusion counts. Validate
    every positive before emitting any group so a bad row cannot yield a
    partially accepted issue.
    """
    if case.error or not case.targets or result.reason is not None:
        return ()
    if not issue.strip():
        raise ValueError("Missing training issue text")
    modified = {change.path for change in case.changes}
    targets = {change.path for change in case.targets}
    seen: set[tuple[str, str]] = set()
    contents: set[str] = set()

    def check_window(chunk: PythonChunk) -> None:
        if chunk.commit_sha != case.instance.base_commit.lower():
            raise ValueError("Window belongs to another commit")
        if not chunk.content.strip() or not 1 <= chunk.start_line <= chunk.end_line:
            raise ValueError("Empty or invalid training window")
        key = (chunk.path, chunk.symbol)
        if key in seen:
            raise ValueError("Duplicate training window")
        seen.add(key)

    for positive in result.mapping.positives:
        chunk = positive.chunk
        check_window(chunk)
        if chunk.path not in targets or not positive.edits or any(
            not chunk.start_line <= edit.start <= edit.end <= chunk.end_line
            for edit in positive.edits
        ):
            raise ValueError("Positive lacks matching edit evidence")
        contents.add(chunk.content)

    for hit in result.negatives:
        check_window(hit.chunk)
        if hit.chunk.path in modified:
            raise ValueError("Negative comes from a modified file")
        if hit.chunk.content in contents:
            raise ValueError("Negative duplicates training content")
        contents.add(hit.chunk.content)

    return tuple(
        TrainingGroup(case.instance, issue, positive, result.negatives)
        for positive in result.mapping.positives
    )
