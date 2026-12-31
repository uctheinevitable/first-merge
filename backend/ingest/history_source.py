"""Read public GitHub closure events without trusting links embedded in responses."""

from collections.abc import Iterator
from datetime import datetime
import re

from backend.ingest.github import GitHubClient, GitHubError, Record
from database.queries.history import ClosedIssue, MergedPull


def _positive(value: object) -> int:
    if type(value) is not int or value < 1:
        raise GitHubError("Invalid numeric identifier in GitHub history.")
    return value


def _time(value: str) -> datetime:
    parsed = datetime.fromisoformat(value)
    if parsed.tzinfo is None:
        raise GitHubError("Missing time zone in GitHub history.")
    return parsed


def _issue(item: Record) -> ClosedIssue:
    if item["state"] != "closed" or not isinstance(item["title"], str):
        raise GitHubError("Expected a closed issue.")
    return ClosedIssue(
        _positive(item["id"]), _positive(item["number"]), item["title"], item["body"],
        [label["name"] for label in item["labels"]],
        [user["login"] for user in item["assignees"]],
        _time(item["created_at"]), _time(item["updated_at"]), _time(item["closed_at"]),
    )


class HistoryClient(GitHubClient):
    """Use the existing REST transport, visibility check and rate-limit backoff."""

    def _pages(self, path: str) -> Iterator[Record]:
        separator = "&" if "?" in path else "?"
        page = 1
        while True:
            items, links = self._get(f"{path}{separator}per_page=100&page={page}")
            if not isinstance(items, list) or not all(isinstance(item, dict) for item in items):
                raise GitHubError("Expected a GitHub history page.")
            yield from items
            if 'rel="next"' not in links:
                return
            page += 1

    def recent(self, full_name: str, limit: int) -> tuple[int, str, list[ClosedIssue]]:
        """Count distinct issues, skipping PRs interleaved by the issues endpoint."""
        repo = self.repository(full_name)
        name = repo["full_name"]
        path = f"/repos/{name}/issues?state=closed&sort=updated&direction=desc"
        issues: dict[int, ClosedIssue] = {}
        for item in self._pages(path):
            if "pull_request" in item:
                continue
            issue = _issue(item)
            issues.setdefault(issue.github_id, issue)
            if len(issues) == limit:
                break
        return _positive(repo["id"]), name, list(issues.values())

    def closure(
        self, repo_id: int, name: str, issue: ClosedIssue,
    ) -> tuple[str | None, list[MergedPull]]:
        """Match only the current closure, never an earlier fix followed by a reopening."""
        events = self._pages(f"/repos/{name}/issues/{issue.number}/events")
        closing: set[str | None] = set()
        for event in events:
            if event["event"] != "closed" or _time(event["created_at"]) != issue.closed_at:
                continue
            sha = event.get("commit_id")
            if sha is not None and not re.fullmatch(r"[0-9a-f]{40}", sha):
                raise GitHubError("Invalid GitHub closing commit.")
            # A different project can close this issue. Never follow its URL
            # or attribute a fork's commit to the local repository.
            origin = event.get("commit_url")
            if sha and origin and origin.casefold() != (
                f"https://api.github.com/repos/{name}/commits/{sha}".casefold()
            ):
                sha = None
            closing.add(sha)
        if len(closing) != 1:
            return None, []
        commit = closing.pop()
        if not commit:
            return None, []

        # A commit can appear in several PRs. Require the actual merge result,
        # not just a mention, a branch containing the commit or a test merge.
        pulls: dict[int, MergedPull] = {}
        for item in self._pages(f"/repos/{name}/commits/{commit}/pulls"):
            if (item["state"] != "closed" or not item["merged_at"]
                    or item["merge_commit_sha"] != commit or item["base"]["repo"]["id"] != repo_id):
                continue
            key = _positive(item["id"])
            pulls[key] = MergedPull(key, _positive(item["number"]), item["title"],
                                    _time(item["updated_at"]), _time(item["merged_at"]))
        return commit, list(pulls.values())
