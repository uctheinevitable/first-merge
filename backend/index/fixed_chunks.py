"""Overlapping Python windows with original coordinates for live and historical search."""

from bisect import bisect_right
from collections.abc import Iterator, Mapping, Sequence
from dataclasses import dataclass
from io import BytesIO
import re
import tokenize
from typing import Protocol

from backend.index.python_chunks import PythonChunk, PythonSourceError


# Reserve 32 of the 512 model tokens for the passage prompt and path. Longer
# paths may still cause truncation, which the existing measurements capture.
WINDOW = 480
OVERLAP = 64
VERSION = f"fixed-jina-v1-{WINDOW}-{OVERLAP}"


class OffsetTokenizer(Protocol):
    """A fast tokenizer supplies character offsets into the unmodified source."""

    def __call__(self, text: str, *, add_special_tokens: bool, return_offsets_mapping: bool,
                 truncation: bool, verbose: bool) -> Mapping[str, Sequence[tuple[int, int]]]: ...


@dataclass(frozen=True)
class FixedChunks:
    """Use the pinned encoder tokenizer without executing or importing snapshot code."""

    tokenizer: OffsetTokenizer

    def __call__(self, path: str, commit_sha: str, data: bytes) -> Iterator[PythonChunk]:
        try:
            encoding, _ = tokenize.detect_encoding(BytesIO(data).readline)
            source = data.decode(encoding)
        except (SyntaxError, UnicodeError, LookupError, ValueError) as error:
            raise PythonSourceError(f"Cannot decode {ascii(path)}") from error
        if "\x00" in source:
            raise PythonSourceError(f"Null byte in {ascii(path)}")
        if not source.strip():
            return
        encoded = self.tokenizer(
            source, add_special_tokens=False, return_offsets_mapping=True,
            truncation=False, verbose=False,
        )
        offsets = encoded["offset_mapping"]
        if not offsets:
            raise ValueError("Missing token offsets for nonempty Python source")
        # Count CRLF once. A trailing newline belongs to the line it terminates.
        starts = [0, *(match.end() for match in re.finditer(r"\r\n?|\n", source))]
        for first in range(0, len(offsets), WINDOW - OVERLAP):
            stop = min(first + WINDOW, len(offsets))
            begin, end = offsets[first][0], offsets[stop - 1][1]
            if not 0 <= begin < end <= len(source):
                raise ValueError("Invalid token offsets for fixed window")
            # Slice characters instead of decoding token fragments. Multiple byte
            # tokens can refer to the same Unicode character. Token positions
            # distinguish repeated fragments on a single very long line.
            content = source[begin:end]
            if content.strip():
                yield PythonChunk(
                    path, commit_sha, f"window-{first}-{stop}",
                    bisect_right(starts, begin), bisect_right(starts, end - 1), content,
                )
            if stop == len(offsets):
                break
