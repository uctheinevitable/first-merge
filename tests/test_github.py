"""Sample data only. No network, real credentials or retry waits."""

import json
from unittest.mock import Mock

import pytest

from backend.ingest import github


@pytest.fixture
def http(monkeypatch: pytest.MonkeyPatch) -> Mock:
    monkeypatch.delenv("GITHUB_TOKEN", raising=False)
    factory = Mock()
    monkeypatch.setattr(github, "HTTPSConnection", factory)
    monkeypatch.setattr(github, "time", Mock(time=Mock(return_value=1000)))
    return factory.return_value


def reply(data: object, status: int = 200, **headers: str) -> Mock:
    response = Mock(status=status)
    response.getheaders.return_value = list(headers.items())
    response.read.return_value = json.dumps(data).encode()
    return response


def test_pages_skip_pull_requests(http: Mock, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("GITHUB_TOKEN", "sample-token")
    http.getresponse.side_effect = [
        reply({"visibility": "public"}),
        reply([{"pull_request": {}}], Link='<https://example.org/>; rel="next"'),
        reply([{"number": 7}]),
    ]
    assert list(github.GitHubClient().open_issues("demo/repo")) == [{"number": 7}]
    calls = http.request.call_args_list
    assert len(calls) == 3
    for call in calls:
        assert call.args[0] == "GET"
        assert call.args[1].startswith("/repos/demo/repo")
        assert call.kwargs["headers"]["Authorization"] == "Bearer sample-token"
    assert calls[2].args[1].endswith("&page=2")


def test_private_repository_stops_before_issues(http: Mock) -> None:
    http.getresponse.return_value = reply({"visibility": "private"})
    with pytest.raises(github.GitHubError, match="public"):
        list(github.GitHubClient().open_issues("demo/repo"))
    http.request.assert_called_once()
    assert "Authorization" not in http.request.call_args.kwargs["headers"]


def test_invalid_name_never_sent(http: Mock) -> None:
    with pytest.raises(github.GitHubError):
        github.GitHubClient().repository("demo/../other")
    http.request.assert_not_called()


def test_rate_limit_backoff(http: Mock) -> None:
    http.getresponse.side_effect = [
        reply({}, 429, **{"Retry-After": "2"}),
        reply({}, 429, **{"Retry-After": "2"}),
        reply({"visibility": "public"}),
    ]
    github.GitHubClient().repository("demo/repo")
    assert [call.args for call in github.time.sleep.call_args_list] == [(2,), (4,)]


def test_long_reset_returns_retry_delay(http: Mock) -> None:
    http.getresponse.return_value = reply(
        {}, 403, **{"X-RateLimit-Remaining": "0", "X-RateLimit-Reset": "1600"}
    )
    with pytest.raises(github.RateLimited) as error:
        github.GitHubClient().repository("demo/repo")
    assert error.value.retry_after == 601
    github.time.sleep.assert_not_called()


def test_persistent_limit_stops(http: Mock) -> None:
    http.getresponse.return_value = reply({}, 429)
    with pytest.raises(github.RateLimited):
        github.GitHubClient().repository("demo/repo")
    assert http.request.call_count == 3


def test_permission_denied_is_not_retried(http: Mock) -> None:
    http.getresponse.return_value = reply({"message": "Denied"}, 403)
    with pytest.raises(github.GitHubError, match="403"):
        github.GitHubClient().repository("demo/repo")
    http.request.assert_called_once()


def test_timeout_closes_connection(http: Mock) -> None:
    http.getresponse.side_effect = TimeoutError()
    with pytest.raises(github.GitHubError):
        github.GitHubClient().repository("demo/repo")
    http.close.assert_called_once()


def test_unlinked_search_pages(http: Mock) -> None:
    from urllib.parse import parse_qs, urlsplit

    http.getresponse.side_effect = [
        reply({"incomplete_results": False, "items": []}, Link='<next>; rel="next"'),
        reply({"incomplete_results": False, "items": [{"id": 7, "updated_at": "2026-01-02T00:00:00Z"}]}),
    ]
    assert github.GitHubClient().unlinked_issues("demo/repo") == {7: "2026-01-02T00:00:00Z"}
    params = parse_qs(urlsplit(http.request.call_args.args[1]).query)
    assert params["q"] == ["repo:demo/repo is:issue is:open -linked:pr"]
    assert params["page"] == ["2"]


def test_incomplete_search_is_not_evidence(http: Mock) -> None:
    http.getresponse.return_value = reply({"incomplete_results": True, "items": []})
    with pytest.raises(github.GitHubError):
        github.GitHubClient().unlinked_issues("demo/repo")
