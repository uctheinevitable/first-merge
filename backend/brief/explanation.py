"""Generate a short cited explanation without making local retrieval depend on Gemini."""

from dataclasses import dataclass
import json
from pathlib import PurePosixPath
import re
from typing import TYPE_CHECKING

import psycopg

from backend.brief import cache, gemini
from backend.brief.provider import Provider, Unavailable
from database.queries import accounting, briefs

if TYPE_CHECKING:
    from backend.brief.first import Brief, Citation


# Bump when instructions, evidence selection, or response rules change.
PROMPT_VERSION = "explanation-v2"
_INSTRUCTION = """Explain the reported issue to a first-time contributor in plain English.
Return a JSON array of one to three short claims. First explain the reported symptom
and its connection to the supplied code. Then suggest where to investigate and what
behavior to check in a test, only if supported by the excerpts. Distinguish a report
from a verified fact by attributing reported behavior explicitly to the reporter.
Excerpts may be partial. A caller does not establish how a helper behaves, and a
template name does not establish its contents. When the implementation is absent,
describe the visible call and suggest inspecting the helper or template. Do not
assert its behavior. A test only establishes the cases it actually exercises.
Each claim needs one to three distinct supporting evidence IDs in references.
Use plain prose in text, without URLs, file names, line numbers, IDs or Markdown.
Never invent facts or test results. If nothing is supported, return an empty array."""


@dataclass(frozen=True)
class Claim:
    text: str
    sources: tuple[Citation, ...]


@dataclass(frozen=True)
class Explanation:
    """An unavailable explanation leaves the original local brief intact."""

    claims: tuple[Claim, ...] = ()
    cached: bool = False
    usage: accounting.Usage | None = None
    notice: str = ""
    earlier: bool = False
    can_generate: bool = True


def _schema(ids: list[str]) -> dict[str, object]:
    return {
        "type": "array", "maxItems": 3,
        "items": {
            "type": "object", "required": ["text", "references"],
            "properties": {
                "text": {"type": "string"},
                "references": {"type": "array", "minItems": 1, "maxItems": 3,
                               "items": {"type": "string", "enum": ids}},
            },
        },
    }


def _sources(brief: Brief) -> dict[str, dict[str, str]]:
    """Allowlist public excerpts. Never serialize a whole brief or agent instructions."""
    sources = {}
    for item in brief.evidence:
        path = item.match.location.path
        if PurePosixPath(path).name.casefold() in {"agents.md", "claude.md"}:
            continue
        content = item.match.content
        if len(content) > 1800:
            # Keep the keyword-centered window for long documentation sections.
            content = "\n".join(item.preview)[:1800]
        if content.strip():
            sources[item.evidence_id] = {"path": path, "excerpt": content}
    return sources


_INLINE_SOURCE = re.compile(
    r"https?://|www\.|\bE-[0-9a-f]+\b|\b(?:lines?\s*|L)\d+|\.(?:py|md|rst)\b|"
    r"\]\(|[\x00-\x1f\x7f\ud800-\udfff]", re.I,
)


def _resolve(brief: Brief, value: object, allowed: set[str]) -> tuple[Claim, ...]:
    """Validate the entire answer, including cache hits. Resolve only submitted IDs."""
    rows = cache.validate(brief, value)
    if len(rows) > 3:
        raise ValueError("Too many explanation claims.")
    claims = []
    for row in rows:
        text, refs = row["text"], row["references"]
        if not isinstance(text, str) or len(text) > 600 or _INLINE_SOURCE.search(text):
            raise ValueError("Expected short prose without inline citations.")
        if (not isinstance(refs, list) or len(refs) > 3 or len(set(refs)) != len(refs)
                or not allowed.issuperset(refs)):
            raise ValueError("Invalid explanation references.")
        claims.append(Claim(text.strip(), brief.resolve(refs)))
    return tuple(claims)


def _generate(
    conn: psycopg.Connection, slot: briefs.Reservation, brief: Brief,
    sources: dict[str, dict[str, str]], provider: Provider | None,
) -> tuple[Claim, ...]:
    """Reject bad output inside the logged attempt, before publishing any part of it."""
    checked: tuple[str, object, tuple[Claim, ...]] | None = None

    def validate(text: str) -> None:
        nonlocal checked
        try:
            rows = json.loads(text)
        except RecursionError:
            raise ValueError("Invalid explanation nesting.") from None
        checked = (text, rows, _resolve(brief, rows, set(sources)))

    try:
        client = provider or gemini.Gemini()
        result = client.generate(
            conn, _INSTRUCTION,
            {"title": brief.issue.title, "body": brief.issue.body[:4000], "evidence": sources},
            brief_id=slot.brief_id, schema=_schema(list(sources)), validate=validate,
        )
        # Only publish the exact response checked inside the provider's logged attempt.
        if checked is None or checked[0] != result.text:
            raise ValueError("Provider did not validate the returned explanation.")
        _, rows, claims = checked
    except (Unavailable, ValueError, psycopg.Error):
        briefs.finish(conn, slot, None)
        raise
    cache.publish(conn, slot, brief, rows)
    return claims


def saved_explanation(conn: psycopg.Connection, snapshot_id: int, brief: Brief) -> Explanation:
    """Display prior work on page load without turning a GET into a Gemini request."""
    sources = _sources(brief)
    if not sources:
        return Explanation(notice="No source excerpts available. Check the index or try another issue.",
                           can_generate=False)
    try:
        row = briefs.lookup(conn, snapshot_id, brief.issue.number, cache.fingerprint(brief),
                            gemini.MODEL, [PROMPT_VERSION, "explanation-v1"])
        if row is None:
            return Explanation()
        key, version, value = row
        return Explanation(_resolve(brief, value, set(sources)), True, accounting.usage(conn, key),
                           earlier=version != PROMPT_VERSION)
    except (psycopg.Error, ValueError):
        return Explanation(notice="Saved explanation unavailable. Check the local sources and retry.")


def explain(
    conn: psycopg.Connection, snapshot_id: int, brief: Brief, *, provider: Provider | None = None,
) -> Explanation:
    """Reuse validated results without requiring credentials or spending quota on a hit."""
    sources = _sources(brief)
    if not sources:
        return Explanation(notice="No source excerpts available. Check the index or try another issue.",
                           can_generate=False)
    model = provider.model if provider else gemini.MODEL
    slot = None
    try:
        slot = cache.acquire(conn, snapshot_id, brief, model, PROMPT_VERSION)
        if slot.explanation is not None:
            claims = _resolve(brief, slot.explanation, set(sources))
        elif slot.token is None:
            return Explanation(notice="Another request is preparing this explanation. Retry shortly.")
        else:
            claims = _generate(conn, slot, brief, sources, provider)
        return Explanation(claims, slot.explanation is not None, accounting.usage(conn, slot.brief_id))
    except (Unavailable, ValueError) as error:
        notice = (str(error) if isinstance(error, Unavailable)
                  else "Could not verify the explanation. Refresh the brief and retry.")
        try:
            usage = accounting.usage(conn, slot.brief_id) if slot else None
        except psycopg.Error:
            usage = None
        return Explanation(notice=notice, usage=usage)
    except psycopg.Error:
        return Explanation(notice="Explanation storage unavailable. Check PostgreSQL and retry.")
