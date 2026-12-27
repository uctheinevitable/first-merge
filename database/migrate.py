"""Apply trusted, numbered SQL files from FirstMerge's migrations directory."""

from pathlib import Path
import re

import psycopg

MIGRATIONS = Path(__file__).with_name("migrations")


def migrate(conn: psycopg.Connection, folder: Path = MIGRATIONS) -> int:
    files: dict[int, Path] = {}
    for path in folder.glob("*.sql"):
        match = re.fullmatch(r"([0-9]+)_.+\.sql", path.name)
        if not match or int(match[1]) in files:
            raise ValueError(f"Invalid or duplicate migration number in {path.name}")
        files[int(match[1])] = path

    with conn.transaction():
        conn.execute("""
            CREATE TABLE IF NOT EXISTS schema_migrations (
                version bigint PRIMARY KEY,
                filename text NOT NULL,
                applied_at timestamptz NOT NULL DEFAULT now()
            )
        """)
        conn.execute("LOCK TABLE schema_migrations IN EXCLUSIVE MODE")
        applied = dict(conn.execute("SELECT version, filename FROM schema_migrations"))
        count = 0
        for number, path in sorted(files.items()):
            if number in applied:
                if applied[number] != path.name:
                    raise ValueError(f"Migration {number} was renamed")
                continue
            conn.execute(path.read_text(encoding="utf-8-sig"))
            conn.execute(
                "INSERT INTO schema_migrations (version, filename) VALUES (%s, %s)",
                (number, path.name),
            )
            count += 1
        return count


if __name__ == "__main__":
    from database.connection import connect

    with connect() as connection:
        total = migrate(connection)
    print(f"Migrations applied: {total}")
