"""Split snapshot Python files into citable definitions without importing them."""

import argparse
import ast
from bisect import bisect_left
from collections.abc import Iterator
from dataclasses import dataclass
from io import BytesIO, StringIO
import tokenize

from backend.ingest.github import GitHubError
from backend.ingest.snapshot import fetch_snapshot


@dataclass(frozen=True, slots=True)
class PythonChunk:
    path: str
    commit_sha: str
    symbol: str
    start_line: int
    end_line: int
    content: str


class PythonSourceError(ValueError):
    """A file could not be decoded or parsed. Other files can still be indexed."""


def _decorator_lines(source: str) -> list[int]:
    # An AST decorator expression can start several lines after its @.
    starts: list[int] = []
    statement_start = True
    for token in tokenize.generate_tokens(StringIO(source, newline=None).readline):
        if token.type in (tokenize.INDENT, tokenize.DEDENT, tokenize.COMMENT, tokenize.NL):
            continue
        if statement_start and token.string == "@":
            starts.append(token.start[0])
        statement_start = token.type == tokenize.NEWLINE
    return starts


def chunk_python(path: str, commit_sha: str, data: bytes) -> Iterator[PythonChunk]:
    """Yield definitions in source order with one-based, inclusive line ranges."""
    try:
        encoding, _ = tokenize.detect_encoding(BytesIO(data).readline)
        source = data.decode(encoding)
        tree = ast.parse(source, filename=path)
        decorators = _decorator_lines(source) if "@" in source else []
    except (SyntaxError, UnicodeError, LookupError, ValueError, RecursionError,
            tokenize.TokenError) as error:
        raise PythonSourceError(f"Cannot parse {ascii(path)} ({type(error).__name__})") from error

    # Keep CRLF intact. str.splitlines() would also count form feeds as newlines.
    lines = StringIO(source, newline="").readlines()
    stack: list[tuple[ast.AST, str]] = [(tree, "")]
    while stack:
        node, scope = stack.pop()
        if isinstance(node, (ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef)):
            scope = f"{scope}.{node.name}" if scope else node.name
            start = node.lineno
            if node.decorator_list:
                index = bisect_left(decorators, start) - len(node.decorator_list)
                if index < 0:
                    raise PythonSourceError(f"Cannot locate decorators in {ascii(path)}")
                start = decorators[index]
            end = node.end_lineno
            if end is None:
                raise PythonSourceError(f"Missing end line in {ascii(path)}")
            yield PythonChunk(path, commit_sha, scope, start, end, "".join(lines[start - 1:end]))
        for child in reversed(list(ast.iter_child_nodes(node))):
            stack.append((child, scope))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("repository", help="Public GitHub owner/repo")
    parser.add_argument("path", help="Repository-relative Python path, e.g. src/click/core.py")
    args = parser.parse_args()
    try:
        snapshot = fetch_snapshot(args.repository)
        for path, data in snapshot.files():
            if path != args.path or not path.endswith(".py"):
                continue
            print(f"{ascii(path)} at {snapshot.commit_sha}")
            count = 0
            for count, chunk in enumerate(chunk_python(path, snapshot.commit_sha, data), 1):
                print(f"L{chunk.start_line}-L{chunk.end_line}  {ascii(chunk.symbol)}")
            print(f"Definitions: {count}")
            return
    except (GitHubError, PythonSourceError, OSError) as error:
        parser.exit(1, f"{error}\n")
    parser.error("Python file not found in this snapshot.")


if __name__ == "__main__":
    main()
