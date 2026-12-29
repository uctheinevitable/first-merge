"""Split Markdown and reStructuredText by heading without rendering directives."""

import argparse
from collections.abc import Iterator
from dataclasses import dataclass
from io import StringIO
from pathlib import PurePosixPath
import re
from string import punctuation

from backend.ingest.github import GitHubError
from backend.ingest.snapshot import fetch_snapshot


@dataclass(frozen=True, slots=True)
class DocumentationSection:
    path: str
    commit_sha: str
    heading: str | None
    start_line: int
    end_line: int
    content: str


class DocumentationSourceError(ValueError):
    """The file is unsupported or cannot be stored as UTF-8 text."""


def _markdown(lines: list[str]) -> Iterator[tuple[int, str]]:
    fence = ""
    title = ""
    # Keep a leading YAML metadata block in the preamble.
    first = 0
    if lines and lines[0].rstrip() == "---":
        first = next((i + 1 for i in range(1, len(lines))
                      if lines[i].rstrip() in {"---", "..."}), 0)
    for i, raw in enumerate(lines):
        if i < first:
            continue
        line = raw.rstrip()
        if fence:
            marker = line.lstrip(" ")
            if (len(line) - len(marker) <= 3 and len(marker) >= len(fence)
                    and not marker.strip(fence[0])):
                fence = ""
            continue
        opening = re.match(r" {0,3}(`{3,}|~{3,})", line)
        if opening:
            fence = opening[1]
            title = ""
            continue
        hash_title = re.fullmatch(r" {0,3}#{1,6}(?:[ \t]+(.*))?", line)
        if hash_title:
            text = hash_title[1] or ""
            yield i, re.sub(r"(^|[ \t])#+$", "", text).strip()
            title = ""
        elif re.fullmatch(r" {0,3}(?:=+|-+)", line):
            if title:
                yield i - 1, title
            title = ""
        elif re.match(r"    |\t| {0,3}(?:>|[-+*]\s|\d+[.)]\s)", line):
            title = ""
        else:
            title = line.strip()


def _adornment(line: str) -> bool:
    return bool(line) and line[0] in punctuation and not line.strip(line[0])


def _rst(lines: list[str]) -> Iterator[tuple[int, str]]:
    i = 0
    while i + 1 < len(lines):
        top = lines[i].rstrip()
        overline = _adornment(top)
        title_index = i + int(overline)
        if title_index + 1 >= len(lines):
            break
        title = lines[title_index].rstrip()
        bottom = lines[title_index + 1].rstrip()
        if (title and not _adornment(title) and _adornment(bottom)
                and len(bottom) >= len(title.strip())
                and (top == bottom if overline else not title[0].isspace())
                and not title.lstrip().startswith(".. ")):
            yield i, title.strip()
            i = title_index + 2
        else:
            i += 1


def chunk_documentation(
    path: str, commit_sha: str, data: bytes
) -> Iterator[DocumentationSection]:
    """Keep heading markup and original line endings in each non-overlapping section."""
    suffix = PurePosixPath(path).suffix.lower()
    if suffix not in {".md", ".rst"}:
        raise DocumentationSourceError(f"Unsupported documentation file {ascii(path)}")
    try:
        text = data.decode("utf-8-sig")
    except UnicodeDecodeError as error:
        raise DocumentationSourceError(f"Invalid UTF-8 in {ascii(path)}") from error
    if "\x00" in text:
        raise DocumentationSourceError(f"Null character in {ascii(path)}")
    lines = StringIO(text, newline="").readlines()
    headings = _markdown(lines) if suffix == ".md" else _rst(lines)
    start = 0
    heading = None
    # Zero-based exclusive stops are also one-based inclusive end lines.
    for stop, next_heading in headings:
        content = "".join(lines[start:stop])
        if content.strip():
            yield DocumentationSection(path, commit_sha, heading, start + 1, stop, content)
        start, heading = stop, next_heading
    content = "".join(lines[start:])
    if content.strip():
        yield DocumentationSection(path, commit_sha, heading, start + 1, len(lines), content)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("repository", help="Public GitHub owner/repo")
    parser.add_argument("path", nargs="?", help="Documentation path (defaults to root README)")
    args = parser.parse_args()
    try:
        snapshot = fetch_snapshot(args.repository)
        for path, data in snapshot.files():
            if args.path is None:
                if path.lower() not in {"readme.md", "readme.rst"}:
                    continue
            elif path != args.path:
                continue
            print(f"{ascii(path)} at {snapshot.commit_sha}")
            count = 0
            sections = chunk_documentation(path, snapshot.commit_sha, data)
            for count, section in enumerate(sections, 1):
                label = ascii(section.heading) if section.heading is not None else "(no heading)"
                print(f"L{section.start_line}-L{section.end_line}  {label}")
            print(f"Sections: {count}")
            return
    except (GitHubError, DocumentationSourceError, OSError) as error:
        parser.exit(1, f"{error}\n")
    parser.error("Documentation file not found in this snapshot.")


if __name__ == "__main__":
    main()
