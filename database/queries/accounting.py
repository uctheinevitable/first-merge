"""Audit each provider attempt separately. Keep text, credentials and raw errors out."""

from dataclasses import dataclass
from decimal import Decimal
from typing import Literal

import psycopg
from psycopg.rows import class_row


type Purpose = Literal["brief", "question", "agent"]
type Outcome = Literal["success", "failed", "rate_limited", "invalid"]


def begin(
    conn: psycopg.Connection, model: str, *, brief_id: int | None, purpose: Purpose = "brief",
) -> int:
    """Call before each attempt on an idle connection so pending rows survive interruption."""
    with conn.transaction():
        row = conn.execute("""
            INSERT INTO llm_calls (brief_id, purpose, requested_model)
            VALUES (%s, %s, %s) RETURNING id
        """, (brief_id, purpose, model)).fetchone()
        assert row is not None
        return row[0]


def finish(
    conn: psycopg.Connection, call_id: int, outcome: Outcome, latency_ms: int, *,
    response_model: str | None = None, input_tokens: int | None = None,
    output_tokens: int | None = None,
) -> None:
    """Record reported usage, including thinking tokens in output. Never infer missing counts.

    Use the rate in effect at attempt start. Unknown response models stay unpriced.
    PostgreSQL numeric arithmetic avoids rounding tiny estimates to whole cents.
    """
    with conn.transaction():
        row = conn.execute("""
            WITH attempt AS (
                SELECT c.id, p.id AS price_id, p.input_per_million, p.output_per_million
                FROM llm_calls c LEFT JOIN LATERAL (
                    SELECT * FROM model_pricing
                    WHERE model = coalesce(%(model)s::text, c.requested_model)
                      AND recorded_at <= c.started_at
                    ORDER BY recorded_at DESC LIMIT 1
                ) p ON true WHERE c.id = %(id)s
            )
            UPDATE llm_calls c SET outcome = %(outcome)s, latency_ms = %(latency)s,
                response_model = %(model)s, input_tokens = %(inputs)s, output_tokens = %(outputs)s,
                pricing_id = a.price_id,
                estimated_cost = (%(inputs)s::bigint * a.input_per_million
                                + %(outputs)s::bigint * a.output_per_million) / 1000000
            FROM attempt a WHERE c.id = a.id AND c.outcome = 'pending'
            RETURNING c.id
        """, {"model": response_model, "id": call_id, "outcome": outcome, "latency": latency_ms,
              "inputs": input_tokens, "outputs": output_tokens}).fetchone()
        if row is None:
            raise ValueError("Unknown or already finalized LLM attempt.")


@dataclass(frozen=True)
class Usage:
    attempts: int
    input_tokens: int | None
    output_tokens: int | None
    latency_ms: int | None
    estimated_cost: Decimal | None
    currency: str | None


def usage(conn: psycopg.Connection, brief_id: int, purpose: Purpose = "brief") -> Usage:
    """SQL SUM ignores NULLs. Expose a total only when every attempt reported that field."""
    with conn.transaction(), conn.cursor(row_factory=class_row(Usage)) as cursor:
        row = cursor.execute("""
            SELECT count(*) AS attempts,
                CASE WHEN count(input_tokens) = count(*) THEN sum(input_tokens)::bigint END AS input_tokens,
                CASE WHEN count(output_tokens) = count(*) THEN sum(output_tokens)::bigint END AS output_tokens,
                CASE WHEN count(latency_ms) = count(*) THEN sum(latency_ms)::bigint END AS latency_ms,
                CASE WHEN count(estimated_cost) = count(*) AND count(DISTINCT currency) = 1
                     THEN sum(estimated_cost) END AS estimated_cost,
                CASE WHEN count(DISTINCT currency) = 1 THEN min(currency) END AS currency
            FROM llm_calls c LEFT JOIN model_pricing p ON p.id = c.pricing_id
            WHERE brief_id = %s AND purpose = %s
        """, (brief_id, purpose)).fetchone()
        assert row is not None
        return row
