"""Sample data. All cache writes stay in pytest's temporary directory."""

from hashlib import sha256
from pathlib import Path
from unittest.mock import Mock

import pytest

from backend.index import chunk_cache as cache
from backend.index.documentation_chunks import DocumentationSection
from backend.index.python_chunks import PythonSourceError


SHA = "a" * 40
CODE = b"def demo(): return 1\n"


def test_reuse_across_commits_skips_parser(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    first = cache.cached_chunks(1, SHA, "demo.py", CODE, root=tmp_path)
    assert not first.cached
    assert first.content_hash == sha256(CODE).hexdigest()
    original, = first.chunks
    assert original.chunk_id.version == 5
    assert original.content_hash == sha256(CODE).hexdigest()
    monkeypatch.setattr(cache, "chunk_python", Mock(side_effect=AssertionError))
    other = cache.cached_chunks(1, "b" * 40, "demo.py", CODE, root=tmp_path)
    assert other.cached
    assert other.chunks[0].source.commit_sha == "b" * 40
    assert other.chunks[0].chunk_id == original.chunk_id


def test_repository_and_path_change_identity_only(tmp_path: Path) -> None:
    ids = set()
    for repo, path in [(1, "demo.py"), (2, "demo.py"), (1, "src/demo.py")]:
        result = cache.cached_chunks(repo, SHA, path, CODE, root=tmp_path)
        assert result.cached == bool(ids)
        item, = result.chunks
        assert item.source.path == path
        ids.add(item.chunk_id)
    assert len(ids) == 3


def test_changed_file_preserves_only_unchanged_locations(tmp_path: Path) -> None:
    def identify(data: bytes) -> cache.IndexedChunk:
        result = cache.cached_chunks(1, SHA, "demo.py", data, root=tmp_path)
        assert not result.cached
        return result.chunks[0]

    original = identify(CODE)
    assert identify(CODE + b"# Sample data\n").chunk_id == original.chunk_id
    moved = identify(b"\n" + CODE)
    assert moved.content_hash == original.content_hash
    assert moved.chunk_id != original.chunk_id
    assert identify(CODE.replace(b"1", b"2")).chunk_id != original.chunk_id


def test_version_invalidates_parse_only(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    first = cache.cached_chunks(1, SHA, "demo.py", CODE, root=tmp_path)
    monkeypatch.setitem(cache.VERSIONS, ".py", "python-test")
    second = cache.cached_chunks(1, SHA, "demo.py", CODE, root=tmp_path)
    assert not second.cached
    assert second.chunker_version != first.chunker_version
    assert second.chunks == first.chunks


def test_formats_are_isolated_and_headingless_sections_survive(tmp_path: Path) -> None:
    data = b"Intro\n\n# Setup\n"
    for suffix, count in [("py", 0), ("md", 2), ("rst", 1)]:
        path = f"docs/demo.{suffix}"
        first = cache.cached_chunks(1, SHA, path, data, root=tmp_path)
        second = cache.cached_chunks(1, SHA, path, data, root=tmp_path)
        assert not first.cached and second.cached
        assert first.chunks == second.chunks
        assert len(second.chunks) == count
        if count:
            source = second.chunks[0].source
            assert isinstance(source, DocumentationSection)
            assert source.heading is None


def test_corrupt_cache_is_rebuilt(tmp_path: Path) -> None:
    first = cache.cached_chunks(1, SHA, "demo.py", CODE, root=tmp_path)
    entry, = tmp_path.rglob("*.cache")
    entry.write_bytes(entry.read_bytes().replace(b"return 1", b"return 2"))
    assert cache.cached_chunks(1, SHA, "demo.py", CODE, root=tmp_path) == first
    assert cache.cached_chunks(1, SHA, "demo.py", CODE, root=tmp_path).cached


def test_failed_parse_is_never_cached(tmp_path: Path) -> None:
    with pytest.raises(PythonSourceError):
        cache.cached_chunks(1, SHA, "demo.py", b"def broken(:", root=tmp_path)
    assert not list(tmp_path.rglob("*.cache"))
