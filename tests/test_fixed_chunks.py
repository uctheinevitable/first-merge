"""Sample data using one character per token to make window boundaries exact."""

from pathlib import Path
from unittest.mock import Mock

import pytest

from backend.index.chunk_cache import cached_chunks
from backend.index.fixed_chunks import FixedChunks, OVERLAP, WINDOW
from backend.index.python_chunks import PythonSourceError


def offsets(text: str, **options: bool) -> dict[str, list[tuple[int, int]]]:
    assert options["return_offsets_mapping"] and not options["truncation"]
    assert not options["add_special_tokens"]
    return {"offset_mapping": [(i, i + 1) for i in range(len(text))]}


def test_exact_window_and_overlap_without_a_redundant_tail() -> None:
    parse = FixedChunks(offsets)
    data = b"x" * WINDOW
    assert len(list(parse("a.py", "sha", data))) == 1
    chunks = list(parse("a.py", "sha", data + b"y"))
    assert [c.content for c in chunks] == ["x" * WINDOW, "x" * OVERLAP + "y"]
    assert all(c.start_line == c.end_line == 1 for c in chunks)


def test_original_offsets_crlf_unicode_and_trailing_newline() -> None:
    source = "é" * (WINDOW - 2) + "\r\ny\r\n"
    first, second = FixedChunks(offsets)("a.py", "sha", source.encode())
    assert (first.start_line, first.end_line) == (1, 1)
    assert (second.start_line, second.end_line) == (1, 2)
    assert first.content + second.content[OVERLAP:] == source


def test_python_encoding_module_scope_and_bad_input() -> None:
    parse = FixedChunks(offsets)
    data = b"# coding: latin-1\nname = 'caf\xe9'\n"
    assert list(parse("a.py", "sha", data))[0].content == data.decode("latin-1")
    assert not list(parse("a.py", "sha", b" \n"))
    with pytest.raises(PythonSourceError):
        list(parse("a.py", "sha", b"\x00"))


def test_same_line_windows_have_distinct_ids_and_cache_isolation(tmp_path: Path) -> None:
    data = b"#" * (2 * WINDOW - OVERLAP)
    tokenizer = Mock(side_effect=offsets)
    fixed = FixedChunks(tokenizer)
    ast = cached_chunks(1, "old", "a.py", data, root=tmp_path)
    first = cached_chunks(1, "old", "a.py", data, root=tmp_path, fixed=fixed)
    again = cached_chunks(1, "new", "a.py", data, root=tmp_path, fixed=fixed)
    assert not ast.chunks and not first.cached and again.cached
    assert len({item.chunk_id for item in first.chunks}) == 2
    assert [item.chunk_id for item in first.chunks] == [item.chunk_id for item in again.chunks]
    assert all(item.source.commit_sha == "new" for item in again.chunks)
    tokenizer.assert_called_once()
