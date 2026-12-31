"""Inspect local explanation cache and provider accounting without making API calls."""

import psycopg

from database.connection import connect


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
            calls = conn.execute("""
                SELECT count(*), count(*) FILTER (WHERE outcome = 'pending'),
                       count(*) FILTER (WHERE estimated_cost IS NULL)
                FROM llm_calls
            """).fetchone()
    except psycopg.Error as error:
        raise SystemExit(f"Check PostgreSQL and migration 006 ({error.sqlstate}).") from None
    assert cache is not None and calls is not None
    for model, currency, inputs, outputs in rates:
        print(f"{model} | {currency} per million tokens | input {inputs} | output {outputs}")
    print("Free tier · estimate at list price only")
    print(f"Cached explanations: {cache[0]} | Reserved: {cache[1]}")
    print(f"LLM attempts: {calls[0]} | Pending: {calls[1]} | Unknown cost: {calls[2]}")


if __name__ == "__main__":
    main()
