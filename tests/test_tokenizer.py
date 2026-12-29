"""Sample data for the shared BM25 tokenizer."""

import pytest

from backend.index.tokenizer import tokenize


@pytest.mark.parametrize(
    "text",
    ["get_user_name", "getUserName", "GetUserName", "Get user name"],
)
def test_issue_and_identifier_use_same_terms(text: str) -> None:
    assert tokenize(text) == ["get", "user", "name"]


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("HTTPServerError", ["http", "server", "error"]),
        ("parseJSON", ["parse", "json"]),
        ("__MAX_RETRIES__", ["max", "retries"]),
        ("HTTP404Error v2", ["http", "404", "error", "v", "2"]),
        ("src/app.py:42", ["src", "app", "py", "42"]),
        ("caféÉté", ["café", "été"]),
        ("x = x + y", ["x", "x", "y"]),
        (" \n__...()", []),
        ("", []),
    ],
)
def test_token_boundaries(text: str, expected: list[str]) -> None:
    assert tokenize(text) == expected
