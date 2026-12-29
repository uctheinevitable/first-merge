"""Local repository summaries and removal."""

from database.connection import connect


def summaries() -> list[tuple[int, str, int]]:
    with connect() as conn:
        return conn.execute("""
            SELECT r.github_id, r.full_name, count(i.github_id)
            FROM repositories r
            LEFT JOIN issues i ON i.repository_id = r.github_id AND i.state = 'open'
            GROUP BY r.github_id
            ORDER BY lower(r.full_name)
        """).fetchall()


def remove_local(repository_id: int) -> None:
    with connect() as conn:
        conn.execute("DELETE FROM repositories WHERE github_id = %s", (repository_id,))
