"""Reuse parsed source across snapshots while keeping each citation local."""

import argparse
from dataclasses import dataclass
from hashlib import sha256
import json
from pathlib import Path, PurePosixPath
from tempfile import TemporaryDirectory
from uuid import NAMESPACE_URL, UUID, uuid5

from backend.index.documentation_chunks import DocumentationSection, chunk_documentation
from backend.index.fixed_chunks import FixedChunks, VERSION as FIXED_VERSION
from backend.index.python_chunks import PythonChunk, chunk_python
from backend.ingest.github import GitHubError
from backend.ingest.snapshot import fetch_snapshot


ROOT = Path(__file__).resolve().parents[2] / "caches" / "chunks"
# Bump the affected version when parsing rules or the cache format change.
VERSIONS = {".py": "python-v1", ".md": "markdown-v1", ".rst": "rst-v1"}
NAMESPACE = uuid5(NAMESPACE_URL, "urn:firstmerge:chunk:v1")

type Source = PythonChunk | DocumentationSection


@dataclass(frozen=True, slots=True)
class IndexedChunk:
    source: Source
    content_hash: str
    chunk_id: UUID


@dataclass(frozen=True, slots=True)
class FileChunks:
    content_hash: str
    chunker_version: str
    chunks: tuple[IndexedChunk, ...]
    cached: bool


def _label(source: Source) -> str | None:
    return source.symbol if isinstance(source, PythonChunk) else source.heading


def _identify(repository_id: int, source: Source) -> IndexedChunk:
    digest = sha256(source.content.encode("utf-8")).hexdigest()
    # A JSON array distinguishes null headings, empty headings and embedded delimiters.
    name = json.dumps([
        repository_id, source.path, _label(source), source.start_line, source.end_line, digest,
    ], separators=(",", ":"))
    return IndexedChunk(source, digest, uuid5(NAMESPACE, name))


def _checksum(target: Path, payload: bytes) -> bytes:
    # Bind the payload to its format and file hash, including after a misplaced copy.
    key = f"{target.parent.name}/{target.name}\n".encode("ascii")
    digest = sha256(key)
    digest.update(payload)
    return digest.hexdigest().encode("ascii")


def _save(target: Path, sources: list[Source]) -> None:
    rows = [[_label(s), s.start_line, s.end_line, s.content] for s in sources]
    payload = json.dumps(rows, ensure_ascii=False, separators=(",", ":")).encode("utf-8")
    checksum = _checksum(target, payload)
    target.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=target.parent) as folder:
        temp = Path(folder) / "entry"
        temp.write_bytes(checksum + b"\n" + payload)
        temp.replace(target)


def _load(target: Path, path: str, commit_sha: str, python: bool) -> list[Source] | None:
    try:
        checksum, _, payload = target.read_bytes().partition(b"\n")
        if checksum != _checksum(target, payload):
            return None
        rows = json.loads(payload)
        if not isinstance(rows, list):
            return None
        sources: list[Source] = []
        for row in rows:
            if not isinstance(row, list) or len(row) != 4:
                return None
            label, start, end, content = row
            if (not isinstance(label, str) and (python or label is not None)
                    or type(start) is not int or type(end) is not int
                    or not 1 <= start <= end or not isinstance(content, str)):
                return None
            if python:
                sources.append(PythonChunk(path, commit_sha, label, start, end, content))
            else:
                sources.append(DocumentationSection(path, commit_sha, label, start, end, content))
        return sources
    except (FileNotFoundError, ValueError, RecursionError):
        return None


def cached_chunks(
    repository_id: int, commit_sha: str, path: str, data: bytes, *, root: Path = ROOT,
    fixed: FixedChunks | None = None,
) -> FileChunks:
    """Cache successful parses, including files with no definitions."""
    suffix = PurePosixPath(path).suffix.lower()
    if suffix not in VERSIONS:
        raise ValueError(f"Unsupported source path {ascii(path)}")
    # A fixed-window experiment must never consume an AST cache entry.
    version = FIXED_VERSION if fixed is not None and suffix == ".py" else VERSIONS[suffix]
    digest = sha256(data).hexdigest()
    target = root / version / f"{digest}.cache"
    sources = _load(target, path, commit_sha, suffix == ".py")
    cached = sources is not None
    if sources is None:
        parse = (fixed or chunk_python) if suffix == ".py" else chunk_documentation
        sources = list(parse(path, commit_sha, data))
        _save(target, sources)
    chunks = tuple(_identify(repository_id, source) for source in sources)
    return FileChunks(digest, version, chunks, cached)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("repository", help="Public GitHub owner/repo")
    parser.add_argument("path", help="Repository-relative Python or documentation path")
    args = parser.parse_args()
    try:
        snapshot = fetch_snapshot(args.repository)
        for path, data in snapshot.files():
            if path != args.path:
                continue
            result = cached_chunks(snapshot.repository_id, snapshot.commit_sha, path, data)
            print(f"{ascii(path)} at {snapshot.commit_sha}")
            print(f"File SHA-256: {result.content_hash}")
            print(f"Chunk cache: {'hit' if result.cached else 'miss'} ({result.chunker_version})")
            print(f"Chunks: {len(result.chunks)}")
            for item in result.chunks[:5]:
                s = item.source
                print(f"{item.chunk_id}  L{s.start_line}-L{s.end_line}  {ascii(_label(s))}")
            return
    except (GitHubError, ValueError, OSError) as error:
        parser.exit(1, f"{error}\n")
    parser.error("Source file not found in this snapshot.")


if __name__ == "__main__":
    main()
