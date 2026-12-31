"""Build a local contribution brief from a cached issue and a stored snapshot."""

import argparse
from collections.abc import Callable
from dataclasses import dataclass
from io import StringIO
from pathlib import Path, PurePosixPath

import psycopg

from backend.brief.evidence import evidence_id, source_url
from backend.brief.guidance import Guidance, contribution_rules
from backend.brief.reproduction import reported_steps
from backend.brief.search import search
from backend.index.bm25 import ROOT
from backend.index.pipeline import cached_source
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
    tests: tuple[Citation, ...] = ()
    runner: Citation | None = None
    guidance: Guidance = Guidance()

    @property
    def evidence(self) -> tuple[Citation, ...]:
        """A ranked hit can also appear in the reproduction checklist."""
        ranked = self.code + self.docs
        extra = self.tests + ((self.runner,) if self.runner else ())
        return ranked + tuple(item for item in extra if item not in ranked)

    @property
    def reported_steps(self) -> str:
        """Keep reporter-supplied text separate from FirstMerge's checklist."""
        return reported_steps(self.issue.body)

    @property
    def reproduction_steps(self) -> tuple[str, ...]:
        """Keep the CLI and page consistent when evidence is incomplete."""
        return (
            "Compare the reported input, environment and expected behavior with this commit.",
            ("Inspect the suggested tests for the reported case. If missing, add a regression case."
             if self.tests else
             "No matching Python tests found. Look for the nearest suite and add a regression case."),
            ("Review the documented example and project setup before testing in your own checkout."
             if self.runner else
             "No test command identified. Check the project's setup and testing guide first."),
            "Confirm the case fails before the fix, then passes after it. Check the surrounding suite.",
        )

    def __post_init__(self) -> None:
        """Reject mixed snapshots and ambiguous IDs before exposing a brief."""
        seen: set[str] = set()
        for item in self.evidence:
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
        allowed = {item.evidence_id: item for item in self.evidence}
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
    test_reasons = {hit.chunk_id: reason for hit, reason in result.tests}
    for hit in result.candidates:
        if hit.location.path not in files:
            reasons = (result.reasons.get(hit.chunk_id), test_reasons.get(hit.chunk_id))
            files[hit.location.path] = cite(issue, hit, terms, " · ".join(filter(None, reasons)))
        if len(files) == 5:
            break
    docs = tuple(cite(issue, hit, terms) for hit in result.docs)
    tests = []
    for hit, reason in result.tests:
        ranked = files.get(hit.location.path)
        if ranked and ranked.match.chunk_id == hit.chunk_id:
            tests.append(ranked)
        else:
            tests.append(cite(issue, hit, terms, reason))
    runner = None
    if result.runner:
        # A one-line section can already be a ranked documentation hit.
        runner = next((doc for doc in docs if doc.match.chunk_id == result.runner.chunk_id
                       and doc.match.location == result.runner.location), None)
        if runner is None:
            runner = cite(issue, result.runner, terms)
    if progress:
        progress("Checking contribution guides and pull request templates")
    # Release the read transaction before an optional public community lookup.
    try:
        with conn.transaction():
            repository, snapshot = cached_source(conn, snapshot_id)
    except ValueError:
        guidance = Guidance(notices=("Cached ZIP unavailable. Restore it to check contribution rules.",),
                            complete=False)
    else:
        if (repository, snapshot.commit_sha) != (issue.repository, issue.commit_sha):
            raise ValueError("Repository changed during analysis. Retry the search.")
        guidance = contribution_rules(repository, snapshot)
    return Brief(issue, tuple(files.values()), docs, result.method, result.notice,
                 result.omitted, tuple(tests), runner, guidance)


def _display(text: str) -> str:
    # Escape control characters in untrusted terminal output.
    return ascii(text)[1:-1]


def _show_guidance(guidance: Guidance) -> None:
    """Print review tasks and links without interpreting repository markup."""
    print("\nBefore you contribute")
    for notice in guidance.notices:
        print(_display(notice))
    for guide in guidance.guides:
        for policy in guide.policies:
            print("Possible AI guidance:", _display(policy.label))
            for line in policy.text.splitlines():
                print("  |", _display(line))
            print(policy.url)
    print("PR checklist")
    for guide in guidance.guides:
        print(f"[ ] Review {guide.kind.lower()}:", _display(guide.source.label))
        print(guide.source.url)
        for task in guide.tasks:
            print("    [ ]", _display(task.text), task.url)
        for link in guide.links:
            print("External reference:", _display(link))
    print("[ ] FirstMerge reminder: review the diff and record the tests you ran.")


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
    _show_guidance(brief.guidance)
    print(f"Code search: {brief.method} | Documentation: BM25")
    if brief.notice:
        print(brief.notice)
    if brief.confidence_warning:
        print(f"Low confidence · {brief.confidence_warning}")
    if brief.omitted:
        print(f"Semantic query tokens omitted: {brief.omitted}. BM25 used the full issue.")
    print("\nHow to reproduce · No tests run by FirstMerge")
    if excerpt := brief.reported_steps:
        print("From the issue (unverified):")
        for line in excerpt.splitlines():
            print("  |", _display(line))
    for step, instruction in enumerate(brief.reproduction_steps, 1):
        print(f"{step}. {instruction}")
    if brief.runner:
        print(f"Documented example [{brief.runner.evidence_id}]:",
              _display(brief.runner.preview[0].strip()))
        print(brief.runner.url)
    for heading, citations in (("Code", brief.code), ("Suggested tests", brief.tests),
                               ("Documentation", brief.docs)):
        print(f"\n{heading}")
        if not citations:
            print("No matches. Try another issue or check the indexed files.")
        for item in citations:
            loc = item.match.location
            print(f"\n[{item.evidence_id}] {_display(loc.path)} L{loc.start_line}-L{loc.end_line} "
                  f"{_display(item.title)}")
            if item.reason:
                print(" · ".join(_display(part) for part in item.reason.split(" · ")))
            if item.keywords:
                print("Matched terms in path or text:", _display(", ".join(item.keywords)))
            for number, line in enumerate(item.preview, item.preview_start):
                print(f"{number:5} | {_display(line)}")
            print(item.url)


if __name__ == "__main__":
    main()
