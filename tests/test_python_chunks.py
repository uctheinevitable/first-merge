"""Sample data. Parse source bytes without network access or repository imports."""

import pytest

from backend.index.python_chunks import PythonChunk, PythonSourceError, chunk_python


SHA = "a" * 40


def parse(data: bytes) -> list[PythonChunk]:
    return list(chunk_python("src/demo.py", SHA, data))


def test_nested_scopes_and_source_order() -> None:
    source = (
        b"class Client:\n"
        b"    async def fetch(self):\n"
        b"        if True:\n"
        b"            def decode(): return 1\n"
        b"        return decode()\n"
        b"    def close(self): pass\n"
        b"\n"
        b"def fetch(): pass"
    )
    chunks = parse(source)
    assert [(c.symbol, c.start_line, c.end_line) for c in chunks] == [
        ("Client", 1, 6),
        ("Client.fetch", 2, 5),
        ("Client.fetch.decode", 4, 4),
        ("Client.close", 6, 6),
        ("fetch", 8, 8),
    ]
    assert chunks[0].content == source.decode().split("\n\n")[0] + "\n"
    assert chunks[2].content == "            def decode(): return 1\n"
    assert chunks[-1] == PythonChunk("src/demo.py", SHA, "fetch", 8, 8, "def fetch(): pass")


def test_decorators_include_at_sign_and_preserve_crlf() -> None:
    source = (
        b"@(\r\n    decorate\r\n)\r\n"
        b"@other\r\n"
        b"class Model:\r\n"
        b"    @staticmethod\r\n"
        b"    def apply(x, y):\r\n"
        b"        return x @ y\r\n"
    )
    model, method = parse(b"# Sample data\r\n" + source)
    assert (model.start_line, model.end_line) == (2, 9)
    assert model.content == source.decode()
    assert (method.start_line, method.end_line) == (7, 9)
    assert method.content.startswith("    @staticmethod\r\n")


def test_declared_encoding_and_physical_lines() -> None:
    chunk, = parse(b"# coding: latin-1\n# \f\ndef label(): return 'caf\xe9'\n")
    assert chunk.start_line == 3
    assert chunk.content == "def label(): return 'café'\n"


def test_module_statements_are_never_executed() -> None:
    assert parse(b"raise RuntimeError('Sample data')\n# def fake(): pass\n") == []


@pytest.mark.parametrize("source", [b"def bad(:", b"\xff", b"# coding: unknown-encoding\n"])
def test_invalid_source_reports_path(source: bytes) -> None:
    with pytest.raises(PythonSourceError, match="src/demo.py"):
        parse(source)
