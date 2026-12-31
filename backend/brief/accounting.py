"""Inspect local explanation cache and provider accounting without making API calls."""

import psycopg

from database.connection import connect
from database.queries.accounting import report


def main() -> None:
    """Show installed rates and actual database counts, including unfinished attempts."""
    try:
        with connect() as conn:
            rates = conn.execute("""
                SELECT DISTINCT ON (model) model, currency, input_per_million, output_per_million
                FROM model_pricing ORDER BY model, recorded_at DESC
            """).fetchall()
            cache = conn.execute("""
                SELECT count(completed_at), count(*) FILTER (WHERE reserved_until > clock_timestamp())
                FROM briefs
            """).fetchone()
            costs = report(conn)
    except psycopg.Error as error:
        raise SystemExit(f"Check PostgreSQL and migration 006 ({error.sqlstate}).") from None
    assert cache is not None
    for model, currency, inputs, outputs in rates:
        print(f"{model} | {currency} per million tokens | input {inputs} | output {outputs}")
    print("Free tier · estimate at list price only")
    print(f"Cached explanations: {cache[0]} | Reserved: {cache[1]}")
    calls = costs.attempts + costs.question_attempts + costs.other_attempts
    print(f"LLM attempts: {calls} | Pending: {costs.pending} | Unknown cost: {costs.unknown_cost}")
    print(f"Completed brief attempts: {costs.attempts} | Questions: {costs.question_attempts} "
          f"| Other: {costs.other_attempts}")
    if costs.completed:
        latency = f"{costs.mean_ms:.2f} ms" if costs.mean_ms is not None else "Unknown"
        print(f"Average per brief: {costs.price_label} ({costs.priced}/{costs.completed} priced) "
              f"| {latency} ({costs.timed}/{costs.completed} timed)")


if __name__ == "__main__":
    main()
