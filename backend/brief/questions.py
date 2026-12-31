"""Use a private question to select public evidence for one issue."""

from dataclasses import dataclass
from pathlib import Path, PurePosixPath

import psycopg

from backend.brief import cache, gemini
from backend.brief.explanation import Claim, PROMPT_VERSION, generate_claims, public_sources
from backend.brief.first import Brief, Citation, cite
from backend.brief.provider import Unavailable
from backend.index.bm25 import ROOT
from backend.index.tokenizer import tokenize
from backend.retrieve.bm25 import retrieve_terms
from database.queries import accounting, briefs
from database.queries.retrieval import load_issue


LIMIT = 160
_COMMON = frozenset(
    "what where when why which who how can could should would does did the and for are "
    "with this that issue about please explain help show from start look into here "
    "run running test tests testing code file files function functions fix change "
    "need check find use work works happen happens reproduce reproduction trigger "
    "cause causes behavior behaviour problem error steps first look begin".split()
)


@dataclass(frozen=True)
class Answer:
    """The current panel only. No transcript or question text is written to PostgreSQL."""

    question: str
    claims: tuple[Claim, ...] = ()
    sources: tuple[Citation, ...] = ()
    notice: str = ""
    usage: accounting.Usage | None = None
    reported_steps: str = ""
    local: bool = False


def validate_question(value: str) -> str:
    """Enforce the same single-line limit for form and direct requests."""
    text = value.strip()
    if not text or len(text) > LIMIT or not text.isprintable() or not tokenize(text):
        raise ValueError(f"Enter a question of 1–{LIMIT} characters on one line.")
    return text


def _direct(brief: Brief, question: str, words: set[str]) -> Answer | None:
    """Use direct evidence for broad requests. Preserve retrieval for specific symbols."""
    specific = words - _COMMON - {"regression", "pytest", "please", "bug", "here", "locally"}
    if any(len(term) > 2 for term in specific):
        return None
    if words & {"reproduce", "reproduction", "trigger"} and brief.reported_steps:
        return Answer(question, reported_steps=brief.reported_steps, local=True)
    if words & {"test", "tests", "testing", "pytest", "regression"} and brief.tests:
        claims = [Claim("Start with this suggested test file. Check whether it covers the reported case.",
                        (brief.tests[0],))]
        if len(brief.tests) > 1:
            claims.append(Claim("Check these related tests for existing coverage.", brief.tests[1:]))
        if brief.runner:
            claims.append(Claim("Documented example for review: " + brief.runner.preview[0].strip(),
                                (brief.runner,)))
        return Answer(question, tuple(claims), local=True)
    return None


def _task(words: set[str]) -> str:
    if words & {"test", "testing", "tests", "pytest", "regression"}:
        return "Identify a relevant test and explain what behavior to verify. Never guess a command."
    if words & {"reproduce", "reproduction", "trigger"}:
        return "Explain how to reproduce the reported behavior and what to observe."
    if words & {"install", "setup", "documentation", "docs", "configure"}:
        return "Explain the relevant setup or documented behavior. Never invent missing steps."
    if words & {"where", "start", "file", "files", "change", "fix"}:
        return "Identify where to investigate first and explain why it matters to this issue."
    if words & {"why", "cause", "causes"}:
        return "Explain the likely cause and how to distinguish it from other possibilities."
    return "Explain how the relevant code works in the context of the reported behavior."


def _focus(
    conn: psycopg.Connection, snapshot_id: int, brief: Brief, words: set[str], root: Path,
) -> Brief:
    """Search the pinned snapshot, keeping code and documentation budgets independent."""
    terms = {word for word in words - _COMMON if len(word) > 2}
    testing = bool(words & {"test", "tests", "testing", "pytest", "regression"})
    query = sorted(terms) or tokenize(brief.issue.title)
    with conn.transaction():
        if load_issue(conn, snapshot_id, brief.issue.number) != brief.issue:
            raise ValueError("Issue changed.")
        ranked = retrieve_terms(conn, snapshot_id, query, root=root, limit=12)

    # Allow another chunk of a cited file (for example a helper definition).
    # Other files need a connection to the issue, beyond the question itself.
    paths = {item.match.location.path for item in brief.evidence}
    anchors = {term for term in tokenize(brief.issue.title) if len(term) > 2} - _COMMON
    selected: dict[str, Citation] = {}
    if testing:
        for item in ((brief.runner,) if brief.runner else ()) + brief.tests[:2]:
            selected[item.evidence_id] = item
    for kind, limit in (("code", 3), ("docs", 2)):
        added = 0
        for hit in ranked[kind]:
            path = hit.location.path
            if PurePosixPath(path).name.casefold() in {"agents.md", "claude.md"}:
                continue
            if path not in paths and not anchors.intersection(tokenize(path + " " + hit.content)):
                continue
            item = cite(brief.issue, hit, set(query))
            if item.evidence_id not in selected:
                selected[item.evidence_id] = item
                added += 1
            if added == limit:
                break
    if not terms and not selected:
        for item in brief.evidence[:4]:
            selected[item.evidence_id] = item
    code = tuple(c for c in selected.values() if c.match.location.path.endswith(".py"))
    docs = tuple(c for c in selected.values() if not c.match.location.path.endswith(".py"))
    return Brief(brief.issue, code, docs)


def answer(
    conn: psycopg.Connection, snapshot_id: int, brief: Brief, question: str, *, root: Path = ROOT,
) -> Answer:
    """Select intent locally. Only public source words can enter the provider payload."""
    question = validate_question(question)
    words = set(tokenize(question))
    try:
        direct = _direct(brief, question, words)
        if direct:
            with conn.transaction():
                if load_issue(conn, snapshot_id, brief.issue.number) != brief.issue:
                    raise ValueError("Issue changed.")
            return direct
        focused = _focus(conn, snapshot_id, brief, words, root)
    except (ValueError, OSError, psycopg.Error):
        return Answer(question, notice="Cannot read this snapshot. Reload the brief and retry.")
    sources = public_sources(focused)
    local = tuple(item for item in focused.evidence if item.evidence_id in sources)
    if not local:
        return Answer(question, notice="No matching issue evidence. Try a symbol or test from the trail.")
    vocabulary = {term for source in sources.values() for value in source.values()
                  for term in tokenize(value)}
    focus = sorted(vocabulary.intersection(words) - _COMMON)[:12]
    try:
        client = gemini.Gemini()
        slot = briefs.reserve(conn, snapshot_id, brief.issue, cache.fingerprint(brief),
                              client.model, PROMPT_VERSION, claim_generation=False)
        try:
            _, claims = generate_claims(conn, slot.brief_id, focused, sources, client,
                                        focus=(_task(words), focus))
        except Unavailable as error:
            return Answer(question, sources=local, notice=str(error),
                          usage=accounting.usage(conn, slot.brief_id, "question"))
        return Answer(question, claims, local, usage=accounting.usage(conn, slot.brief_id, "question"))
    except Unavailable as error:
        return Answer(question, sources=local, notice=str(error))
    except (ValueError, psycopg.Error):
        return Answer(question, sources=local, notice="Cannot verify this answer. Reload the brief and retry.")
