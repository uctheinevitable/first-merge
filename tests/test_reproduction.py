"""Sample data for test discovery and source-pinned reproduction guidance."""

from uuid import UUID

import pytest

from backend.brief.reproduction import related_tests, reported_steps, runner_line, runner_section
from backend.retrieve.bm25 import Match
from database.queries.retrieval import Issue, Location


ISSUE = Issue("demo/project", "a" * 40, 7, "PowerShell completion", "split_arg_string()")


def test_quote_only_reported_steps_and_preserve_fenced_comments() -> None:
    example = "1. Open a shell\n~~~python\n# Example\nparse()\n~~~"
    assert reported_steps(f"### Steps to reproduce\n{example}\n## Expected behavior\nOK") == example
    assert reported_steps("No steps to reproduce yet.") == ""
    assert reported_steps("~~~\n## Reproduction\nexample\n~~~") == ""


def test_supplemental_tests_are_distinct_and_order_independent() -> None:
    rows = [
        (UUID(int=1), "src/shell_completion.py\nclass PowerShell: pass"),
        (UUID(int=2), "tests/test_split_arg_string.py\npass"),
        (UUID(int=3), "tests/test_completion.py\npass"),
        (UUID(int=4), "tests/test_completion.py\nPowerShell()"),
        (UUID(int=5), "tests/shell_test.py\npass"),
        (UUID(int=6), "tests/conftest.py\nPowerShell()"),
        (UUID(int=7), "tests/test_other.py\npass"),
        (UUID(int=8), "tests/test_tools.py\nPowerShell()"),
    ]
    ranked = [(UUID(int=1), 1.0)]
    selected = related_tests(rows, ranked, ISSUE)
    assert list(selected) == [UUID(int=i) for i in (2, 4, 5)]
    assert list(related_tests(rows[::-1], ranked, ISSUE)) == list(selected)
    assert related_tests(rows[5:7], [], ISSUE) == {}


def test_module_name_can_link_a_test_when_title_has_no_clue() -> None:
    rows = [(UUID(int=1), "src/parser.py\npass"), (UUID(int=2), "test_parser.py\npass")]
    assert list(related_tests(rows, [(UUID(int=1), 1.0)], ISSUE)) == [UUID(int=2)]


def test_prefer_guide_and_keep_exact_source_line() -> None:
    body = "# Tests\r\n    $ python -m pytest -q\r\nMore details."
    rows = [(UUID(int=1), "README.md\nmake test"), (UUID(int=2), "CONTRIBUTING.md\n" + body)]
    assert runner_section(rows) == UUID(int=2)
    section = Match(UUID(int=2), 0.0, Location("CONTRIBUTING.md", "Tests", 7, 9), body)
    example = runner_line(section)
    assert example.location == Location("CONTRIBUTING.md", "Tests", 8, 8)
    assert example.content == "    $ python -m pytest -q\r\n"


@pytest.mark.parametrize("line", ["pytest is required", "pytest && other", "pytest; echo x",
                                  "pip install pytest", "pytest | more", ""])
def test_no_invented_runner_or_compound_shell_command(line: str) -> None:
    assert runner_section([(UUID(int=1), "README.md\n" + line)]) is None
