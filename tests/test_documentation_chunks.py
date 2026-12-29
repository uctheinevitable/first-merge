"""Sample data only. No network or database access."""

import pytest

from backend.index.documentation_chunks import (
    DocumentationSection,
    DocumentationSourceError,
    chunk_documentation,
)


SHA = "a" * 40


def parse(data: bytes, path: str = "README.md") -> list[DocumentationSection]:
    return list(chunk_documentation(path, SHA, data))


def test_markdown_ranges_and_original_text() -> None:
    data = b"Intro\r\n\r\n# Setup ##\r\nInstall\r\n\r\nTests\r\n-----\r\nRun"
    assert parse(data) == [
        DocumentationSection("README.md", SHA, None, 1, 2, "Intro\r\n\r\n"),
        DocumentationSection("README.md", SHA, "Setup", 3, 5, "# Setup ##\r\nInstall\r\n\r\n"),
        DocumentationSection("README.md", SHA, "Tests", 6, 8, "Tests\r\n-----\r\nRun"),
    ]


@pytest.mark.parametrize("marker", [b"~~~", b"\x60" * 3])
def test_examples_do_not_create_headings(marker: bytes) -> None:
    data = b"\n".join([
        b"# Usage", marker + b"python", b"# comment", b"Fake", b"====",
        marker, b"    # indented code", b"", b"---", b"## Usage",
    ])
    first, second = parse(data)
    assert first.heading == second.heading == "Usage"
    assert first.end_line == 9
    assert second.start_line == 10
    assert (first.content + second.content).encode() == data


def test_metadata_and_utf8_bom() -> None:
    data = b"\xef\xbb\xbf---\ntitle: Sample data\n---\nCaf\xc3\xa9\n====\n"
    intro, title = parse(data, "docs/start.MD")
    assert intro.heading is None
    assert (title.heading, title.start_line, title.end_line) == ("Café", 4, 5)


def test_rst_adornments_and_indented_directive_body() -> None:
    data = (
        b"========\n Project\n========\n\n"
        b".. code-block:: text\n\n   Example\n   -------\n\n"
        b"Testing\n~~~~~~~\nRun tests.\n"
    )
    project, testing = parse(data, "docs/guide.rst")
    assert (project.heading, project.start_line, project.end_line) == ("Project", 1, 9)
    assert (testing.heading, testing.start_line, testing.end_line) == ("Testing", 10, 12)
    assert (project.content + testing.content).encode() == data


def test_headingless_document_and_blank_input() -> None:
    path = "CONTRIBUTING.rst"
    assert parse(b"Read this.", path) == [
        DocumentationSection(path, SHA, None, 1, 1, "Read this.")
    ]
    assert parse(b" \n\n") == []


@pytest.mark.parametrize("data", [b"\xff", b"binary\x00data"])
def test_invalid_text_reports_path(data: bytes) -> None:
    with pytest.raises(DocumentationSourceError, match="README.md"):
        parse(data)
