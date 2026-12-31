"""Cache only cited explanations. Code, test results and guidance stay local and current."""

from hashlib import sha256
import json
from typing import TYPE_CHECKING

import psycopg

from database.queries import briefs

if TYPE_CHECKING:
    from backend.brief.first import Brief


def fingerprint(brief: Brief) -> str:
    """Bind issue text and ordered evidence to the key, including same-commit reindexing."""
    payload = [brief.issue.repository, brief.issue.number, brief.issue.commit_sha,
               brief.issue.title, brief.issue.body,
               [[item.evidence_id, item.match.content] for item in brief.evidence]]
    return sha256(json.dumps(payload, ensure_ascii=False, separators=(",", ":")).encode()).hexdigest()


def validate(brief: Brief, claims: object) -> list[dict[str, object]]:
    """Accept only nonempty text claims citing evidence from this specific brief."""
    if not isinstance(claims, list) or not claims:
        raise ValueError("Expected a nonempty list of cited claims.")
    for claim in claims:
        if (not isinstance(claim, dict) or set(claim) != {"text", "references"}
                or not isinstance(claim["text"], str) or not claim["text"].strip()):
            raise ValueError("Invalid explanation claim.")
        brief.resolve(claim["references"])
    return claims


def acquire(
    conn: psycopg.Connection, snapshot_id: int, brief: Brief, model: str, prompt_version: str,
) -> briefs.Reservation:
    """Recheck references on hits. The caller must skip generation unless it owns the slot."""
    slot = briefs.reserve(conn, snapshot_id, brief.issue, fingerprint(brief), model, prompt_version)
    if slot.explanation is not None:
        validate(brief, slot.explanation)
    return slot


def publish(conn: psycopg.Connection, slot: briefs.Reservation, brief: Brief, claims: object) -> None:
    """Release invalid results immediately so the next request can retry."""
    try:
        if fingerprint(brief) != slot.digest:
            raise ValueError("Brief evidence changed during generation.")
        checked = validate(brief, claims)
    except ValueError:
        briefs.finish(conn, slot, None)
        raise
    briefs.finish(conn, slot, checked)
