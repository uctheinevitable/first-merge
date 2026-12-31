"""Small provider boundary for explanations grounded in public repository evidence."""

from collections.abc import Callable
from dataclasses import dataclass
from typing import Protocol

import psycopg

from database.queries.accounting import Purpose


class Unavailable(Exception):
    """Safe message for callers that can fall back to the local brief."""


class DailyQuota(Unavailable):
    """Stop the current batch. The caller may resume after the provider resets."""


@dataclass(frozen=True)
class Generation:
    """Only the final successful attempt. The database also records earlier attempts."""

    text: str
    model: str
    input_tokens: int | None
    output_tokens: int | None
    latency_ms: int
    call_id: int


class Provider(Protocol):
    @property
    def model(self) -> str:
        """Configured model for cache lookup before sending any request."""
        ...

    def generate(
        self, conn: psycopg.Connection, instruction: str, public_data: dict[str, object], *,
        brief_id: int | None, purpose: Purpose = "brief",
        validate: Callable[[str], None] | None = None,
    ) -> Generation:
        """Use trusted application instructions only. A validator rejects text with ValueError."""
        ...
