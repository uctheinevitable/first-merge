"""Read local settings and open short-lived PostgreSQL connections."""

import os
from pathlib import Path

import psycopg
from dotenv import load_dotenv

load_dotenv(Path(__file__).resolve().parents[1] / ".env")


def connect(*, testing: bool = False) -> psycopg.Connection:
    database = "firstmerge_test" if testing else os.getenv("DB_NAME", "firstmerge")
    if not testing and database == "firstmerge_test":
        raise ValueError("Reserve firstmerge_test for automated tests.")
    return psycopg.connect(
        host=os.getenv("DB_HOST", "127.0.0.1"),
        port=os.getenv("DB_PORT", "5432"),
        user=os.getenv("DB_USER", "firstmerge_app"),
        password=os.getenv("DB_PASSWORD"),
        dbname=database,
        connect_timeout=3,
    )


def server_version() -> str:
    with connect() as conn:
        row = conn.execute("SELECT version()").fetchone()
        if row is None:
            raise RuntimeError("PostgreSQL returned no version.")
        return str(row[0])


if __name__ == "__main__":
    print(server_version())
