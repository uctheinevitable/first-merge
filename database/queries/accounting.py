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


@dataclass(frozen=True)
class BriefCosts:
    """Coverage counts make missing response metadata visible beside each average."""

    completed: int
    attempts: int
    priced: int
    timed: int
    mean_cost: Decimal | None
    currency: str | None
    mean_ms: Decimal | None
    question_attempts: int
    other_attempts: int
    pending: int
    unknown_cost: int

    @property
    def price_label(self) -> str:
        """Keep sub-cent estimates readable without rounding unknown usage to zero."""
        if self.mean_cost is None:
            return "Mixed currencies" if self.priced else "Unknown"
        return f"{self.currency} {self.mean_cost:.12f}".rstrip("0").rstrip(".")


def report(conn: psycopg.Connection) -> BriefCosts:
    """Weight each completed cache entry once, regardless of retry count or page views.

    Include failed attempts in the cost and time of a successful generation.
    A missing measurement excludes that brief only from the affected average.
    Never add currencies together. Unattached calls include sample checks and
    historical calls retained after a repository was removed.
    """
    with conn.cursor(row_factory=class_row(BriefCosts)) as cursor:
        row = cursor.execute("""
            WITH per_brief AS (
                SELECT b.id, count(c.id) AS attempts,
                       CASE WHEN count(c.estimated_cost) = count(c.id)
                                 AND count(DISTINCT p.currency) = 1
                            THEN sum(c.estimated_cost) END AS cost,
                       min(p.currency) AS currency,
                       CASE WHEN count(c.latency_ms) = count(c.id)
                            THEN sum(c.latency_ms) END AS elapsed
                FROM briefs b
                LEFT JOIN llm_calls c ON c.brief_id = b.id AND c.purpose = 'brief'
                LEFT JOIN model_pricing p ON p.id = c.pricing_id
                WHERE b.completed_at IS NOT NULL
                GROUP BY b.id
            ), totals AS (
                SELECT count(*) AS completed, coalesce(sum(attempts), 0)::bigint AS attempts,
                       count(cost) AS priced, count(elapsed) AS timed,
                       CASE WHEN count(DISTINCT currency) FILTER (WHERE cost IS NOT NULL) = 1
                            THEN avg(cost) END AS mean_cost,
                       CASE WHEN count(DISTINCT currency) FILTER (WHERE cost IS NOT NULL) = 1
                            THEN min(currency) FILTER (WHERE cost IS NOT NULL) END AS currency,
                       avg(elapsed) AS mean_ms
                FROM per_brief
            ), ledger AS (
                SELECT count(*) AS calls, count(*) FILTER (WHERE purpose = 'question') AS questions,
                       count(*) FILTER (WHERE outcome = 'pending') AS pending,
                       count(*) FILTER (WHERE estimated_cost IS NULL) AS unknown_cost
                FROM llm_calls
            )
            SELECT t.*, l.questions AS question_attempts,
                   l.calls - t.attempts - l.questions AS other_attempts,
                   l.pending, l.unknown_cost
            FROM totals t CROSS JOIN ledger l
        """).fetchone()
        assert row is not None
        return row
