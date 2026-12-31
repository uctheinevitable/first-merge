"""Build a local contribution brief from a cached issue and a stored snapshot."""

import argparse
from collections.abc import Callable
from dataclasses import dataclass
from io import StringIO
from pathlib import Path, PurePosixPath

import psycopg

from backend.brief.evidence import evidence_id, source_url
from backend.brief.search import search
from backend.index.bm25 import ROOT
from backend.index.tokenizer import tokenize
from backend.retrieve.bm25 import Match
from backend.retrieve.fusion import DEPTH, RRF_K
from database.connection import connect
from database.queries.retrieval import Issue


@dataclass(frozen=True)
class Citation:
    """A pinned source link and a short, line-numbered excerpt from that range."""

    match: Match
    url: str
    keywords: tuple[str, ...]
    preview_start: int
    preview: tuple[str, ...]
    evidence_id: str
    reason: str = ""

    @property
    def title(self) -> str:
        """Show a filename instead of the fixed chunker's internal token offsets."""
        loc = self.match.location
        if loc.path.endswith(".py") and (loc.label or "").startswith("window-"):
            return PurePosixPath(loc.path).name
        return loc.label or loc.path


@dataclass(frozen=True)
class Brief:
    """Visible file citations and the search mode actually used for code."""

    issue: Issue
    code: tuple[Citation, ...]
    docs: tuple[Citation, ...]
    method: str = "BM25"
    notice: str = ""
    omitted: int = 0

    def __post_init__(self) -> None:
        """Reject mixed snapshots and ambiguous IDs before exposing a brief."""
        seen: set[str] = set()
        for item in self.code + self.docs:
            url = source_url(self.issue, item.match.location)
            expected = evidence_id(self.issue.number, url, item.match.chunk_id)
            if item.url != url or item.evidence_id != expected:
                raise ValueError("Citation does not belong to this issue and commit.")
            if expected in seen:
                raise ValueError("Duplicate evidence ID in brief.")
            seen.add(expected)

    def resolve(self, references: object) -> tuple[Citation, ...]:
        """Accept a nonempty JSON array of IDs for one claim, or reject it in full.

        Only selected sources qualify. Return their original links and excerpts
        in request order so callers never need to trust generated coordinates.
        """
        if not isinstance(references, list) or not references:
            raise ValueError("Expected a nonempty list of evidence IDs.")
        allowed = {item.evidence_id: item for item in self.code + self.docs}
        if any(not isinstance(key, str) or key not in allowed for key in references):
            raise ValueError("Unknown evidence ID for this brief.")
        return tuple(allowed[key] for key in references)

    @property
    def confidence_warning(self) -> str:
        """Qualify the first code file without suppressing any evidence.

        Run 8 selected the score of two rank-ten hits. Keep the exact boundary
        and revalidate after changing the model, windows or fusion settings.
        BM25 scores and missing matches have no comparable threshold.
        """
        if self.method != "Hybrid" or not self.code or (RRF_K, DEPTH) != (60, 50):
            return ""
        if self.code[0].match.score < 2 / (60 + 10):
            return ("These files may be relevant, but the evidence is too weak "
                    "to name a reliable starting point.")
        return ""


def cite(issue: Issue, match: Match, terms: set[str], reason: str = "") -> Citation:
    """Validate inclusive source lines and center a preview on visible keyword evidence."""
    loc = match.location
    url = source_url(issue, loc)
    # Fixed windows may start or finish mid-line. Count physical lines without
    # claiming the excerpt contains the entire first or last line.
    lines = StringIO(match.content, newline="").readlines()
    if not lines or len(lines) != loc.end_line - loc.start_line + 1:
        raise ValueError("Stored text does not match its citation range. Reindex the snapshot.")

    # Paths are indexed too. A path-only hit previews the beginning of the chunk.
    keywords = terms.intersection(tokenize(loc.path))
    best, most = 0, 0
    for i, line in enumerate(lines):
        overlap = terms.intersection(tokenize(line))
        keywords.update(overlap)
        if len(overlap) > most:
            best, most = i, len(overlap)
    start = max(0, min(best - 2, len(lines) - 5))
    preview = tuple(line.rstrip("\r\n") for line in lines[start:start + 5])
    return Citation(match, url, tuple(sorted(keywords)), loc.start_line + start, preview,
                    evidence_id(issue.number, url, match.chunk_id), reason)


def build_brief(
    conn: psycopg.Connection, snapshot_id: int, number: int, *, root: Path = ROOT,
    progress: Callable[[str], None] | None = None,
) -> Brief:
    """Use the best ranked chunk per code file, matching the validation protocol."""
    result = search(conn, snapshot_id, number, root=root, progress=progress or (lambda _: None))
    issue = result.issue
    terms = set(tokenize(issue.text))
    files: dict[str, Citation] = {}
    for hit in result.candidates:
        if hit.location.path not in files:
            files[hit.location.path] = cite(issue, hit, terms, result.reasons.get(hit.chunk_id, ""))
        if len(files) == 5:
            break
    return Brief(
        issue, tuple(files.values()), tuple(cite(issue, hit, terms) for hit in result.docs),
        result.method, result.notice, result.omitted,
    )


def _display(text: str) -> str:
    # Escape control characters in untrusted terminal output.
    return ascii(text)[1:-1]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("snapshot_id", type=int)
    parser.add_argument("issue_number", type=int)
    args = parser.parse_args()
    try:
        with connect() as conn:
            brief = build_brief(conn, args.snapshot_id, args.issue_number,
                                progress=lambda stage: print(stage, flush=True))
    except psycopg.Error as error:
        parser.exit(1, f"Database read failed ({error.sqlstate or type(error).__name__}).\n")
    except (OSError, ValueError) as error:
        parser.exit(1, f"{error}\n")

    issue = brief.issue
    print(f"{_display(issue.repository)} #{issue.number}  {_display(issue.title)}")
    print(f"Commit {issue.commit_sha}")
    print(f"Code search: {brief.method} | Documentation: BM25")
    if brief.notice:
        print(brief.notice)
    if brief.confidence_warning:
        print(f"Low confidence · {brief.confidence_warning}")
    if brief.omitted:
        print(f"Semantic query tokens omitted: {brief.omitted}. BM25 used the full issue.")
    for heading, citations in (("Code", brief.code), ("Documentation", brief.docs)):
        print(f"\n{heading}")
        if not citations:
            print("No matches. Try another issue or check the indexed files.")
        for item in citations:
            loc = item.match.location
            print(f"\n[{item.evidence_id}] {_display(loc.path)} L{loc.start_line}-L{loc.end_line} "
                  f"{_display(item.title)}")
            if item.reason:
                print(item.reason)
            if item.keywords:
                print("Matched terms in path or text:", _display(", ".join(item.keywords)))
            for number, line in enumerate(item.preview, item.preview_start):
                print(f"{number:5} | {_display(line)}")
            print(item.url)


if __name__ == "__main__":
    main()
