"""Read public GitHub repository metadata and open issues."""

from collections.abc import Iterator
from http.client import HTTPException, HTTPSConnection
import json
import os
from pathlib import Path
import re
import time
from typing import Any
from urllib.parse import urlencode

from dotenv import load_dotenv

load_dotenv(Path(__file__).resolve().parents[2] / ".env")

type Record = dict[str, Any]


class GitHubError(Exception):
    """Safe to show without exposing credentials or response bodies."""


class RateLimited(GitHubError):
    def __init__(self, retry_after: int) -> None:
        self.retry_after = retry_after
        super().__init__(f"GitHub rate limit reached. Retry in {retry_after} seconds.")


def _delay(status: int, headers: dict[str, str], body: bytes, attempt: int) -> int | None:
    if status not in (403, 429):
        return None
    retry = headers.get("retry-after", "")
    exhausted = headers.get("x-ratelimit-remaining") == "0"
    if status == 403 and not (retry or exhausted or b"rate limit" in body.lower()):
        return None
    reset = headers.get("x-ratelimit-reset", "")
    if retry.isdecimal():
        return max(1, int(retry)) * 2**attempt
    if exhausted and reset.isdecimal():
        return max(1, int(reset) - int(time.time()) + 1)
    return 60 * 2**attempt


class GitHubClient:
    def __init__(self) -> None:
        self._headers = {
            "Accept": "application/vnd.github+json",
            "User-Agent": "FirstMerge",
            "X-GitHub-Api-Version": "2026-03-10",
        }
        token = os.getenv("GITHUB_TOKEN", "").strip()
        if token:
            self._headers["Authorization"] = f"Bearer {token}"

    @property
    def token_configured(self) -> bool:
        """Report whether requests carry a token without exposing it or claiming validity."""
        return "Authorization" in self._headers

    def _get(self, path: str) -> tuple[Any, str]:
        attempt = 0
        while True:
            # Fixed host and no redirects keep credentials on api.github.com.
            conn = HTTPSConnection("api.github.com", timeout=20)
            try:
                conn.request("GET", path, headers=self._headers)
                response = conn.getresponse()
                headers = {k.lower(): v for k, v in response.getheaders()}
                body = response.read()
            except (OSError, HTTPException, ValueError):
                raise GitHubError("Could not read from GitHub. Please retry.") from None
            finally:
                conn.close()

            delay = _delay(response.status, headers, body, attempt)
            if delay is not None:
                if attempt == 2 or delay > 120:
                    raise RateLimited(delay)
                time.sleep(delay)
                attempt += 1
                continue
            if response.status != 200:
                raise GitHubError(f"GitHub request failed (HTTP {response.status}).")
            try:
                return json.loads(body), headers.get("link", "")
            except (ValueError, RecursionError):
                raise GitHubError("GitHub returned invalid JSON.") from None

    def repository(self, full_name: str) -> Record:
        """Accept owner/repo, never a caller-supplied API URL."""
        if not re.fullmatch(r"[A-Za-z0-9-]+/[A-Za-z0-9_.-]+", full_name) or (
            full_name.split("/")[-1] in {".", ".."}
        ):
            raise GitHubError("Expected a GitHub repository in owner/repo format.")
        repo, _ = self._get(f"/repos/{full_name}")
        if not isinstance(repo, dict) or repo.get("visibility") != "public":
            raise GitHubError("Only public GitHub repositories are supported.")
        return repo

    def snapshot_ref(self, full_name: str, *, base_commit: str | None = None) -> tuple[int, str]:
        """Resolve live HEAD or verify the exact pre-fix commit requested by a benchmark."""
        if base_commit is not None and not re.fullmatch(r"[0-9a-fA-F]{40}", base_commit):
            raise GitHubError("A historical snapshot requires a full commit SHA.")
        repo_id = self.repository(full_name).get("id")
        if type(repo_id) is not int or repo_id <= 0:
            raise GitHubError("Invalid GitHub repository ID.")
        ref = "HEAD" if base_commit is None else base_commit.lower()
        commit, _ = self._get(f"/repos/{full_name}/commits/{ref}")
        sha = commit.get("sha") if isinstance(commit, dict) else None
        if not isinstance(sha, str) or not re.fullmatch(r"[0-9a-f]{40}", sha):
            raise GitHubError("Invalid GitHub commit SHA.")
        if base_commit is not None and sha != ref:
            raise GitHubError("GitHub returned a different historical commit.")
        return repo_id, sha

    def open_issues(self, full_name: str) -> Iterator[Record]:
        """Check visibility before reading issues, including when using a token."""
        _, issues = self.repository_issues(full_name)
        yield from issues

    def repository_issues(self, full_name: str) -> tuple[Record, Iterator[Record]]:
        """Return verified metadata and a lazy stream of open issues."""
        return self.repository(full_name), self._issue_pages(full_name)

    def _issue_pages(self, full_name: str) -> Iterator[Record]:
        page = 1
        while True:
            # Use the next relation only as a signal. Never follow an external URL.
            items, links = self._get(
                f"/repos/{full_name}/issues?state=open&sort=created&direction=asc"
                f"&per_page=100&page={page}"
            )
            if not isinstance(items, list):
                raise GitHubError("Expected a list of GitHub issues.")
            for item in items:
                if not isinstance(item, dict):
                    raise GitHubError("Invalid GitHub issue.")
                if "pull_request" not in item:
                    yield item
            if 'rel="next"' not in links:
                return
            page += 1

    def unlinked_issues(self, full_name: str) -> dict[int, str]:
        """Only trust explicit search matches, never absence from a result page."""
        matches: dict[int, str] = {}
        # GitHub Search exposes at most 1,000 matches per query.
        for page in range(1, 11):
            params = urlencode({
                "q": f"repo:{full_name} is:issue is:open -linked:pr",
                "per_page": 100, "page": page, "sort": "updated", "order": "desc",
            })
            data, links = self._get(f"/search/issues?{params}")
            if (not isinstance(data, dict) or data.get("incomplete_results") is not False
                    or not isinstance(data.get("items"), list)):
                raise GitHubError("GitHub could not complete the PR check.")
            for item in data["items"]:
                if (not isinstance(item, dict) or not isinstance(item.get("id"), int)
                        or not isinstance(item.get("updated_at"), str)):
                    raise GitHubError("Invalid GitHub search result.")
                matches[item["id"]] = item["updated_at"]
            if 'rel="next"' not in links:
                break
        return matches
