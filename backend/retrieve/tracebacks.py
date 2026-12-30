"""Use Python traceback locations as ranking hints without opening supplied paths."""

from collections.abc import Sequence
import re

from database.queries.evaluation import Prediction


_FRAME = re.compile(r"""^\s*File\s+(['"])([^'"\r\n]+)\1,\s*line\s+([1-9]\d{0,8})\b""")


def matched_frames(text: str, paths: set[str]) -> set[tuple[str, int]]:
    """Resolve exact or unique component suffixes within the candidate set only.

    Allow installation prefixes and Windows separators. A directory-qualified
    frame never falls back to a basename match in a different directory.
    """
    frames = set()
    for line in text.splitlines():
        match = _FRAME.match(line)
        if not match:
            continue
        name = match[2].replace("\\", "/").removeprefix("./")
        if not name.endswith(".py") or ".." in name.split("/"):
            continue
        hits = [p for p in paths if p == name or name.endswith("/" + p)
                or p.endswith("/" + name)]
        if len(hits) == 1:
            frames.add((hits[0], int(match[3])))
    return frames


def boost(text: str, candidates: Sequence[Prediction]) -> list[Prediction]:
    """Move matching line windows first, then other named windows, preserving ties.

    The returned order is authoritative. Scores remain original retrieval scores.
    Repeated frames confer no extra weight and cannot introduce a new candidate.
    """
    frames = matched_frames(text, {item.path for item in candidates})
    if not frames:
        return list(candidates)
    named = {path for path, _ in frames}

    def priority(item: Prediction) -> int:
        if item.path not in named:
            return 2
        return 0 if any(path == item.path and item.start_line <= line <= item.end_line
                        for path, line in frames) else 1

    return sorted(candidates, key=priority)
