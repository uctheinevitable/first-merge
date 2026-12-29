"""Read the local issue board without making network requests."""

from dataclasses import dataclass

from psycopg.rows import class_row

from database.connection import connect


@dataclass(frozen=True)
class BoardIssue:
    repository: str
    number: int
    title: str
    labels: list[str]
    assigned: bool
    days: int
    linked: bool | None


def open_issues(q: str, beginner: bool, free: bool, recent: bool,
                sort: str, repo: str) -> list[BoardIssue]:
    query = """
        SELECT r.full_name AS repository, i.number, i.title, i.labels,
               cardinality(i.assignees) > 0 AS assigned,
               greatest(0, floor(extract(epoch FROM (now() - i.updated_at)) / 86400))::int AS days,
               CASE WHEN EXISTS (
                   SELECT 1 FROM issue_pr_links l
                   JOIN pull_requests p ON p.github_id = l.pull_request_id
                   WHERE l.issue_id = i.github_id AND p.state = 'open'
               ) THEN true
               WHEN i.pr_links_checked_at > now() - interval '15 minutes'
                    AND i.pr_links_checked_at >= i.updated_at THEN false
               END AS linked
        FROM issues i JOIN repositories r ON r.github_id = i.repository_id
        WHERE i.state = 'open'
          AND (%(repo)s = '' OR lower(r.full_name) = lower(%(repo)s))
          AND (strpos(lower(i.title), lower(%(q)s)) > 0
               OR i.number::text = %(number)s
               OR EXISTS (SELECT 1 FROM unnest(i.labels) label
                          WHERE strpos(lower(label), lower(%(q)s)) > 0))
          AND (NOT %(beginner)s OR EXISTS (
              SELECT 1 FROM unnest(i.labels) label WHERE lower(label) = 'good first issue'
          ))
          AND (NOT %(free)s OR cardinality(i.assignees) = 0)
          AND (NOT %(recent)s OR i.updated_at >= now() - interval '168 hours')
        ORDER BY CASE WHEN %(sort)s = 'title' THEN lower(i.title) END,
                 i.updated_at DESC, i.github_id
    """
    with connect() as conn, conn.cursor(row_factory=class_row(BoardIssue)) as cursor:
        cursor.execute(query, {
            "q": q, "number": q.removeprefix("#"), "repo": repo,
            "beginner": beginner, "free": free, "recent": recent, "sort": sort,
        })
        return cursor.fetchall()
