"""Fictional fixtures for the local UI. No GitHub requests."""

from dataclasses import dataclass


@dataclass(frozen=True)
class Issue:
    number: int
    title: str
    label: str
    days: int
    summary: str
    module: str
    symbol: str
    code: tuple[str, str, str]
    reason: str
    test: str
    related: str
    assigned: bool = False
    linked: bool = False


ISSUES = (
    Issue(248, "Keep empty fields when parsing CSV rows", "good first issue", 1,
          "Reading a,,c drops the middle field. Keep the empty string so every value stays under the correct column.",
          "csv", "parse_row",
          ("def parse_row(line):", '    fields = line.split(",")', "    return [item for item in fields if item]"),
          "The final filter discards empty strings after splitting.",
          'parse_row("a,,c") == ["a", "", "c"]', "Preserve trailing delimiters"),
    Issue(243, "Handle blank lines in JSON streams", "bug", 3,
          "A blank line between two JSON records stops the reader. Skip whitespace without hiding malformed records.",
          "json", "read_records",
          ("def read_records(lines):", "    for line in lines:", "        yield json.loads(line)"),
          "Every line reaches the decoder, including whitespace.",
          'list(read_records([" ", "1"])) == [1]', "Skip a leading newline", assigned=True),
    Issue(237, "Strip spaces around header names", "good first issue", 6,
          "A space after a delimiter becomes part of the column name. Trim the names while preserving internal spaces.",
          "headers", "column_names",
          ("def column_names(row):", "    names = parse_row(row)", "    return names"),
          "The return statement passes through the original whitespace.",
          'column_names("id, name") == ["id", "name"]', "Normalize header case", linked=True),
    Issue(221, "Reject negative batch sizes", "help wanted", 18,
          "A negative batch size makes the iterator silently produce no rows. Raise ValueError before iteration.",
          "batch", "validate_size",
          ("def validate_size(size):", "    minimum = 1", "    return size"),
          "The minimum is declared but never checked.",
          "pytest.raises(ValueError, validate_size, -1)", "Reject a zero chunk size"),
)
STATES = ("Exploring", "Claimed", "Reproducing", "Fixing", "PR open", "Merged")
