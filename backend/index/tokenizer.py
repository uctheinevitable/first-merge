"""Shared BM25 tokenization for issue text, code and documentation."""

import re


# Match Unicode letters and numbers. Underscores also separate words.
_WORD = re.compile(r"[^\W_]+")


def tokenize(text: str) -> list[str]:
    """Split identifiers before case folding, preserving order and frequency."""
    tokens: list[str] = []
    for match in _WORD.finditer(text):
        word = match.group()
        start = 0
        for i in range(1, len(word)):
            previous, current = word[i - 1], word[i]
            # In HTTPServer, the S starts Server and the P ends HTTP.
            after_acronym = (
                previous.isupper()
                and current.isupper()
                and i + 1 < len(word)
                and word[i + 1].islower()
            )
            if (
                previous.isdigit() != current.isdigit()
                or (previous.islower() and current.isupper())
                or after_acronym
            ):
                tokens.append(word[start:i].casefold())
                start = i
        tokens.append(word[start:].casefold())
    return tokens
