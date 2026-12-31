"""Find likely Python tests and a documented runner without executing repository text."""

from io import StringIO
from pathlib import PurePosixPath
import re
from uuid import UUID

from backend.index.tokenizer import tokenize
from backend.retrieve.bm25 import Match
from database.queries.retrieval import Issue, Location


type Rows = list[tuple[UUID, str]]
_GENERIC = set("the and for with from when not does this that using test tests error fix bug "
               "python pytest import return should have fails failure issue file src".split())


def reported_steps(body: str) -> str:
    """Quote one explicitly labeled section as plain text, preserving fenced examples."""
    collecting = False
    fence = ""
    lines: list[str] = []
    for raw in body.splitlines():
        line = raw.strip()
        if fence:
            if line.startswith(fence) and not line[len(fence):].strip():
                fence = ""
        elif line.startswith(("```", "~~~")):
            fence = line[:3]
        elif not collecting:
            heading = line.lstrip("#").strip(" *:")
            collecting = heading.casefold() in {
                "steps to reproduce", "how to reproduce", "reproduction", "reproduction steps",
            }
            continue
        elif re.match(r"^#{1,6}\s|^\*\*[^*]+\*\*:?$", line) or line.strip(":").casefold() in {
            "expected behavior", "actual behavior", "environment", "versions",
        }:
            break
        if collecting:
            lines.append(raw)
    return "\n".join(lines).strip()


def _terms(text: str) -> set[str]:
    return {t for t in tokenize(text) if len(t) >= 3 and not t.isdecimal()} - _GENERIC


def _test_file(path: str) -> bool:
    name = PurePosixPath(path).name.casefold()
    return name.endswith(".py") and (
        name.startswith("test_") or name.endswith("_test.py") or name in {"test.py", "tests.py"}
    )


def related_tests(
    rows: Rows, ranked: list[tuple[UUID, float]], issue: Issue,
) -> dict[UUID, str]:
    """Choose up to three distinct test files without changing the live ranking.

    BM25 rows start with the path followed by a newline and the indexed text.
    Prefer filename clues over incidental mentions in imports or fixture code.
    """
    paths = {key: text.partition("\n")[0] for key, text in rows}
    module = next((PurePosixPath(paths[k]).stem for k, _ in ranked
                   if k in paths and not _test_file(paths[k])), "")
    title = _terms(issue.title)
    identifiers = set(re.findall(r"\w+", issue.body.casefold()))
    module_terms = _terms(module) - {"init", "main", "utils", "core"}
    clues = title | module_terms
    candidates: list[tuple[int, int, int, int, str, UUID, str]] = []
    for key, text in rows:
        path = paths[key]
        if not _test_file(path):
            continue
        name = PurePosixPath(path)
        subject = name.stem.casefold().removeprefix("test_").removesuffix("_test")
        named = len(subject) >= 4 and subject not in _GENERIC and subject in identifiers
        direct = clues & _terms(name.stem)
        directory = module_terms & _terms(name.parent.name)
        mentions = clues & _terms(text.partition("\n")[2])
        if not named and not direct and not directory and len(mentions) < 2:
            continue
        shared = ", ".join(sorted(direct | directory | mentions)[:6])
        reason = (f"Issue mentions {subject}" if named else
                  f"Shared issue or module terms · {shared}")
        candidates.append((-int(named), -len(direct & title), -len(direct | directory),
                           -len(mentions), path, key, reason))
    selected: dict[UUID, str] = {}
    seen: set[str] = set()
    for _, _, _, _, path, key, reason in sorted(candidates):
        if path not in seen:
            selected[key] = reason
            seen.add(path)
        if len(selected) == 3:
            break
    return selected


# Match standalone examples, not prose mentioning a tool or shell pipelines.
# This is a discovery heuristic, never permission to execute a matching line.
_RUNNER = re.compile(
    r"\s*(?:\$ )?(?:(?:uv run|poetry run) )?"
    r"(?:(?:python3? -m )?(?:pytest|tox|nox)|python3? -m unittest|make tests?)"
    r"(?: +(?:-[\w=.,:-]+|[\w./-]+\.py(?:::[\w:]+)?|tests?[/\w.-]*|discover))*\s*"
)


def runner_section(rows: Rows) -> UUID | None:
    """Prefer contribution guides and testing docs over unrelated examples."""
    choices: list[tuple[int, str, UUID]] = []
    priority = {"contributing": 0, "testing": 1, "development": 2, "readme": 3}
    for key, text in rows:
        path, _, body = text.partition("\n")
        stem = PurePosixPath(path).stem.casefold()
        if stem not in priority and not re.search(
            r"(?im)^#{1,6} +[^\n]*\btest(?:s|ing)?\b|^testing\s*$", body
        ):
            continue
        if any(_RUNNER.fullmatch(line) for line in StringIO(body, newline="")):
            choices.append((priority.get(stem, 4), path, key))
    return min(choices)[2] if choices else None


def runner_line(section: Match) -> Match:
    """Narrow a verified section to the literal example and its physical line."""
    loc = section.location
    lines = StringIO(section.content, newline="").readlines()
    if len(lines) != loc.end_line - loc.start_line + 1:
        raise ValueError("Stored test instructions do not match their citation range.")
    for number, line in enumerate(lines, loc.start_line):
        if _RUNNER.fullmatch(line):
            return Match(section.chunk_id, section.score,
                         Location(loc.path, loc.label, number, number), line)
    raise ValueError("Test instructions changed during analysis. Retry the search.")
