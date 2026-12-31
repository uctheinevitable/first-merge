"""Build source references from snapshot-scoped search results, never model text."""

from hashlib import blake2s
import re
from urllib.parse import quote
from uuid import UUID

from database.queries.retrieval import Issue, Location


def source_url(issue: Issue, loc: Location) -> str:
    """Pin a GitHub link to a full commit and inclusive, one-based line range."""
    return pinned_url(issue.repository, issue.commit_sha, loc)


def pinned_url(repository: str, commit: str, loc: Location) -> str:
    """Community guidelines may come from a different repository than the issue."""
    if not re.fullmatch(r"[A-Za-z0-9-]+/(?!\.{1,2}$)[A-Za-z0-9_.-]+", repository):
        raise ValueError("Invalid citation repository.")
    if not re.fullmatch(r"[0-9a-f]{40}", commit):
        raise ValueError("Invalid citation commit.")
    # Quoting alone leaves dot segments intact. Browsers can normalize them
    # away and navigate outside the commit even in an otherwise valid link.
    if (any(part in {"", ".", ".."} for part in loc.path.split("/"))
            or "\\" in loc.path or re.search(r"[\x00-\x1f\x7f]", loc.path)):
        raise ValueError("Invalid citation path.")
    if not 1 <= loc.start_line <= loc.end_line:
        raise ValueError("Invalid citation range.")

    anchor = f"#L{loc.start_line}"
    if loc.end_line != loc.start_line:
        anchor += f"-L{loc.end_line}"
    plain = "?plain=1" if loc.path.lower().endswith((".md", ".rst")) else ""
    return (f"https://github.com/{repository}/blob/{commit}/"
            f"{quote(loc.path)}{plain}{anchor}")


def evidence_id(number: int, url: str, chunk_id: UUID) -> str:
    """Keep IDs stable across ranking changes but distinct across issues and commits.

    Unchanged chunks can share a UUID across snapshots. The URL supplies the
    repository, commit and coordinates. Only membership in a brief grants a match.
    """
    key = f"{number}:{chunk_id}:{url}".encode("utf-8")
    return "E-" + blake2s(key, digest_size=8).hexdigest()
