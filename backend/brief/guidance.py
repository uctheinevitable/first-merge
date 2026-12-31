"""Read public contribution rules as display-only text, outside search and model prompts."""

from dataclasses import dataclass
from functools import lru_cache
from io import StringIO
from pathlib import PurePosixPath
import re
from time import monotonic
from urllib.parse import urlsplit

from backend.brief.evidence import pinned_url
from backend.ingest.github import GitHubError, RateLimited
from backend.ingest.snapshot import Snapshot, fetch_snapshot
from database.queries.retrieval import Location


_GUIDES = {
    "contributing": "Contribution guide", "development": "Development guide",
    "security": "Security policy", "code_of_conduct": "Code of conduct",
    "ai_policy": "AI policy", "ai-policy": "AI policy", "ai": "AI policy",
}
_AI = re.compile(
    r"\b(?:ai|llms?|artificial intelligence|large language models?|copilot|chatgpt|"
    r"claude|codex|generative tools?|machine.generated|automated code generation)\b", re.I,
)
_TASK = re.compile(r"^\s*[-*+]\s+\[[ xX]\]\s+(.+)")
_LINK = re.compile(r"https://[^\s<>\x00-\x1f`\[\]\"']+", re.I)


def category(path: PurePosixPath) -> str:
    """Recognize scoped agent notes anywhere, but exclude workflows and arbitrary YAML."""
    name = path.name.casefold()
    if name in {"agents.md", "claude.md"}:
        return "Agent notes"
    if path.suffix.casefold() not in {"", ".md", ".rst", ".txt", ".yml", ".yaml"}:
        return ""
    parents = tuple(part.casefold() for part in path.parts[:-1])
    stem = path.stem.casefold()
    if parents in ((), ("docs",), (".github",)):
        if stem in _GUIDES:
            return _GUIDES[stem]
    for base, label in (("pull_request_template", "PR template"), ("issue_template", "Issue template")):
        if (stem == base and parents in ((), ("docs",), (".github",))) or parents in (
            (base,), ("docs", base), (".github", base),
        ):
            return label
    if parents == (".github",) and path.suffix.casefold() in {".md", ".rst", ".txt"}:
        return "Community notes"
    return ""


@dataclass(frozen=True)
class Excerpt:
    """A source excerpt or task label with a link to its physical lines."""

    text: str
    label: str
    url: str


@dataclass(frozen=True)
class Guide:
    kind: str
    source: Excerpt
    policies: tuple[Excerpt, ...]
    tasks: tuple[Excerpt, ...]
    links: tuple[str, ...]


@dataclass(frozen=True)
class Guidance:
    """Keep incomplete reads visible. Silence is never evidence of permission."""

    guides: tuple[Guide, ...] = ()
    notices: tuple[str, ...] = ()
    complete: bool = True


def _external_links(text: str) -> tuple[str, ...]:
    # Never fetch a guide URL. Exclude credentials, ambiguous hosts and schemes
    # that could turn a rendered repository link into executable content.
    links: dict[str, None] = {}
    for match in _LINK.finditer(text):
        url = match.group().rstrip(".,;:!)")
        try:
            parts = urlsplit(url)
            if parts.hostname and re.fullmatch(r"[a-zA-Z0-9.-]+", parts.netloc):
                links[url] = None
        except ValueError:
            continue
    return tuple(links)


def _guide(repo: str, sha: str, path: str, text: str) -> Guide:
    lines = StringIO(text, newline="").readlines()
    kind = category(PurePosixPath(path))

    def excerpt(first: int, last: int) -> Excerpt:
        loc = Location(path, None, first, last)
        label = f"{repo}/{path} · L{first}" + (f"–{last}" if last != first else "")
        return Excerpt("".join(lines[first - 1:last]).rstrip("\r\n"), label,
                       pinned_url(repo, sha, loc))

    # Include nearby qualifying language rather than inferring allow/ban from
    # a keyword. Merge overlapping windows and keep the complete source below.
    ranges: list[tuple[int, int]] = []
    tasks: list[Excerpt] = []
    for number, line in enumerate(lines, 1):
        if kind == "AI policy" or _AI.search(line):
            start, end = max(1, number - 1), min(len(lines), number + 2)
            if ranges and ranges[-1][1] >= start - 1:
                start = ranges.pop()[0]
            ranges.append((start, end))
        task = _TASK.match(line)
        if kind in {"PR template", "Contribution guide", "Development guide"} and task:
            source = excerpt(number, number)
            tasks.append(Excerpt(task[1].strip(), source.label, source.url))
    links = _external_links(text) if kind in {"Contribution guide", "Development guide"} else ()
    return Guide(kind, excerpt(1, len(lines)), tuple(excerpt(*pair) for pair in ranges),
                 tuple(tasks), links)


def read_guides(repo: str, snapshot: Snapshot, *, defaults: bool = False) -> Guidance:
    """Bound display data separately from the archive reader's decompression limits."""
    guides: list[Guide] = []
    notices: list[str] = []
    remaining = 1024 * 1024
    try:
        for path, raw in snapshot.files(select=lambda p: bool(category(p))):
            if defaults and category(PurePosixPath(path)) in {"Agent notes", "Community notes"}:
                continue  # Agent instructions in a separate project have no local scope.
            if len(raw) > remaining or len(guides) + len(notices) >= 100:
                notices.append("Guide display limit reached. Check remaining files on GitHub.")
                return Guidance(tuple(guides), tuple(notices), complete=False)
            remaining -= len(raw)
            try:
                text = raw.decode("utf-8-sig")
                if not text.strip() or "\x00" in text:
                    raise ValueError
                guides.append(_guide(repo, snapshot.commit_sha, path, text))
            except ValueError:
                notices.append(f"Could not display {path}. Review the original on GitHub.")
    except (GitHubError, OSError):
        notices.append("Could not read the pinned archive. Restore the cached ZIP and retry.")
        return Guidance(tuple(guides), tuple(notices), complete=False)
    return Guidance(tuple(guides), tuple(notices))


@lru_cache(maxsize=16)
def _community(repo: str, period: int) -> Guidance:
    """Share the optional GitHub lookup for a short period across issue briefs."""
    try:
        snapshot = fetch_snapshot(repo, allow_rename=False)
        return read_guides(repo, snapshot, defaults=True)
    except RateLimited as error:
        return Guidance(notices=(str(error),), complete=False)
    except (GitHubError, OSError):
        return Guidance(notices=(f"Could not verify public defaults in {repo}. Check GitHub manually.",),
                        complete=False)


def contribution_rules(repo: str, snapshot: Snapshot) -> Guidance:
    """Prefer the pinned project. Only supplement missing guidance from public defaults."""
    local = read_guides(repo, snapshot)
    community = repo.split("/")[0] + "/.github"
    if (not local.complete or repo.casefold() == community.casefold()
            or any(g.kind == "Contribution guide" for g in local.guides)):
        return local
    fallback = _community(community, int(monotonic() // 300))
    present = {g.kind for g in local.guides}
    extra = tuple(g for g in fallback.guides if g.kind not in present)
    notices = local.notices + fallback.notices
    if extra:
        notices += (f"Additional guidance comes from {community} at its own pinned commit.",)
    if not any(g.kind == "Contribution guide" for g in extra):
        notices += ("No contribution guide verified. Check the project website before opening a PR.",)
    return Guidance(local.guides + extra, notices, complete=fallback.complete)
