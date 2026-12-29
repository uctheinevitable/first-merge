"""Read Git unified diffs as data. Never apply a patch or open a path from it."""

from dataclasses import dataclass
import re


_HUNK = re.compile(r"@@ -(\d+)(?:,(\d+))? \+(\d+)(?:,(\d+))? @@.*")


@dataclass(frozen=True)
class Change:
    """Old-side line numbers are one-based. Insertions follow a line, or zero at BOF."""

    path: str
    excluded: str | None
    removed: tuple[int, ...] = ()
    inserted_after: tuple[int, ...] = ()
    # Include unchanged context for snapshot verification, never as a positive edit.
    original: tuple[tuple[int, str], ...] = ()


def _path(value: str) -> str:
    # Reject unsupported Git quoting instead of guessing a different retrieval target.
    if (not value or any(c in value for c in '\\:\x00\t\r"')
            or any(part in {"", ".", ".."} for part in value.split("/"))):
        raise ValueError("Unsafe or unsupported patch path")
    return value


def _parse_file(block: list[str]) -> Change:
    start = next((i for i, line in enumerate(block) if line.startswith("@@")), len(block))
    headers = block[:start]
    old = next((line[4:].split("\t")[0] for line in headers if line.startswith("--- ")), None)
    new = next((line[4:].split("\t")[0] for line in headers if line.startswith("+++ ")), None)
    if old is None and new is None and start == len(block):
        rename = next((line[12:] for line in headers if line.startswith("rename from ")), None)
        if rename and any(line.startswith("rename to ") for line in headers):
            path = _path(rename)
            return Change(path, None if path.endswith(".py") else "non_python")
        raise ValueError("Unsupported binary, metadata-only or incomplete diff")
    if old is None or new is None:
        raise ValueError("Incomplete patch headers")
    if old != "/dev/null" and not old.startswith("a/"):
        raise ValueError("Expected an old-side Git path")
    if new != "/dev/null" and not new.startswith("b/"):
        raise ValueError("Expected a new-side Git path")
    if old == new == "/dev/null":
        raise ValueError("Missing patch path")
    if new != "/dev/null":
        _path(new[2:])
    path = _path(new[2:] if old == "/dev/null" else old[2:])
    reason = "new_file" if old == "/dev/null" else None
    if reason is None and not path.endswith(".py"):
        reason = "non_python"

    original: list[tuple[int, str]] = []
    removed: list[int] = []
    anchors: list[int] = []
    i = start
    while i < len(block):
        match = _HUNK.fullmatch(block[i])
        if not match:
            raise ValueError("Invalid unified diff hunk")
        line, before, _, after = (int(n) if n is not None else 1 for n in match.groups())
        if before and not line:
            raise ValueError("Invalid old-side line number")
        # With a zero-length range Git names the preceding line, not the next one.
        if before == 0:
            line += 1
        i += 1
        while i < len(block) and not block[i].startswith("@@"):
            entry = block[i]
            i += 1
            if entry == "\\ No newline at end of file":
                continue
            if not entry or entry[0] not in " +-":
                raise ValueError("Unexpected patch body")
            if entry[0] == "+":
                anchors.append(line - 1)
            else:
                original.append((line, entry[1:]))
                if entry[0] == "-":
                    removed.append(line)
                line += 1
                before -= 1
            if entry[0] != "-":
                after -= 1
        if before or after:
            raise ValueError("Patch hunk length mismatch")
    if not removed and not anchors:
        raise ValueError("No edits in patch")
    return Change(path, reason, tuple(removed), tuple(dict.fromkeys(anchors)), tuple(original))


def parse_patch(patch: str) -> list[Change]:
    """Keep original paths for edits, renames and deletions. Fail closed on partial diffs."""
    if not patch or not patch.startswith("diff --git "):
        raise ValueError("Missing Git patch")
    # Split only at file boundaries. Deleted source can itself look like a --- header.
    blocks = re.split(r"(?m)^diff --git ", patch.replace("\r\n", "\n"))[1:]
    return [_parse_file(block.removesuffix("\n").split("\n")[1:]) for block in blocks]
