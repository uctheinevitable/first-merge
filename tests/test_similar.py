"""Sample data for local issue similarity. No model downloads or GitHub calls."""

from backend.brief.similar import SimilarResults, related
from database.queries.history import HistoricalIssue
from database.queries.retrieval import Issue


ISSUE = Issue("demo/project", "a" * 40, 7, "PowerShell completion", "split_arg_string")


def test_related_discussion_does_not_need_a_verified_fix() -> None:
    discussion = HistoricalIssue(8, "[rejected AI] PowerShell completion breaks", "", ())
    linked = HistoricalIssue(9, "splitArgString parsing", "", ((20, "Fix splitting"),))
    unrelated = HistoricalIssue(10, "Change background", "unrelated", ())
    result = related(ISSUE, [unrelated, linked, discussion])
    assert result.searched == 3
    assert [item.number for item in result.matches] == [8, 9]
    first, second = result.matches
    assert "completion" in first.terms and not first.pulls
    assert second.pulls == linked.pulls


def test_ties_are_stable_and_limit_is_three() -> None:
    rows = [HistoricalIssue(n, "PowerShell completion", "", ()) for n in (15, 8, 10, 9)]
    result = related(ISSUE, rows)
    assert [item.number for item in result.matches] == [8, 9, 10]
    assert related(ISSUE, rows[::-1]) == result


def test_empty_cache_and_no_match_are_different() -> None:
    assert related(ISSUE, []) == SimilarResults()
    unrelated = HistoricalIssue(8, "project issue", "split_arg_string", ())
    assert related(ISSUE, [unrelated]) == SimilarResults(1)
    generic = Issue("demo/project", "a" * 40, 7, "Project bug report", "Python version")
    assert related(generic, [unrelated]) == SimilarResults(1)
