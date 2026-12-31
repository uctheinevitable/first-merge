"""Cache recent closed issues and merged fixes for one public repository."""

import argparse
from collections.abc import Callable
from dataclasses import dataclass

import psycopg

from backend.ingest.github import GitHubError
from backend.ingest.history_source import HistoryClient
from database.connection import connect
from database.queries import history as sql


@dataclass(frozen=True)
class HistoryResult:
    repository: str
    saved: int
    cached: int
    skipped: int
    fixes: list[tuple[int, int, str]]


def sync_history(
    conn: psycopg.Connection, full_name: str, *, limit: int = 20,
    client: HistoryClient | None = None, progress: Callable[[str], None] | None = None,
) -> HistoryResult:
    """Refresh the recent list on every run and resume completed lookups by revision."""
    if not 1 <= limit <= 100:
        raise ValueError("Choose a history limit from 1 to 100.")
    github = client or HistoryClient()
    saved = cached = skipped = 0
    ids: list[int] = []
    try:
        repo_id, name, issues = github.recent(full_name, limit)
        for index, issue in enumerate(issues, 1):
            if progress:
                progress(f"Checking closed issue #{issue.number} ({index}/{len(issues)}) "
                         f"{ascii(issue.title)[1:-1]}")
            if sql.cached(conn, repo_id, issue):
                cached += 1
            else:
                # Finish all event and PR pages before replacing this issue's evidence.
                sha, pulls = github.closure(repo_id, name, issue)
                if not sql.save(conn, repo_id, name, issue, sha, pulls):
                    skipped += 1
                    continue
                saved += 1
            ids.append(issue.github_id)
    except (KeyError, TypeError, ValueError) as error:
        raise GitHubError("Incomplete GitHub history data.") from error
    return HistoryResult(name, saved, cached, skipped, sql.fixes(conn, repo_id, ids))


def main() -> None:
    """Print only verified pairs from the requested batch, escaping untrusted titles."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("repository", help="Public GitHub owner/repo")
    parser.add_argument("--limit", type=int, default=20, help="Recently updated closed issues (1–100)")
    args = parser.parse_args()
    try:
        with connect() as conn:
            result = sync_history(conn, args.repository, limit=args.limit,
                                  progress=lambda message: print(message, flush=True))
    except psycopg.Error as error:
        parser.exit(1, f"Database error ({error.sqlstate or type(error).__name__}). Check migrations.\n")
    except (GitHubError, ValueError) as error:
        parser.exit(1, f"{error} Completed checks are saved. Rerun to resume.\n")
    print(f"{result.repository} | Saved: {result.saved} | Cached: {result.cached} | "
          f"Skipped conflicting revisions: {result.skipped}")
    print(f"Verified issue and merged PR pairs: {len(result.fixes)}")
    for number, pull, title in result.fixes:
        print(f"Issue #{number} -> PR #{pull}  {ascii(title)[1:-1]}")
        print(f"https://github.com/{result.repository}/pull/{pull}")
    if not result.fixes:
        print("No exact closing commit matches in this batch. Try a larger --limit.")


if __name__ == "__main__":
    main()
