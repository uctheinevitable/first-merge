"""Sample data only. Simulate historical searches inside the rollback-only database fixture."""

from contextlib import nullcontext
from unittest.mock import Mock
from uuid import UUID

import psycopg
import pytest

from backend.ingest.github import GitHubClient, GitHubError, RateLimited
from database.queries.evaluation import Prediction, start_run
from ml.data.history import Case
from ml.data.patches import Change
from ml.data.split import Instance
from ml.eval import baseline
from ml.eval.harness import Measurement
from ml.eval.report import clues


DIGEST = "f" * 64
ONE = Case(Instance("sample/demo", "one", "a" * 40), (Change("a.py", None),))
TWO = Case(Instance("sample/other", "two", "b" * 40), (Change("b.py", None),))
TEXTS = {"one": "Crash in a.py", "two": "Unexpected output"}
HIT = Prediction(UUID(int=1), "a.py", 1, 2, 3.0)
RESULT = Measurement((HIT,), 10, 1, 1, 1, 0, (), 100, 20)


def test_interruption_resume_and_replay(db: psycopg.Connection, monkeypatch: pytest.MonkeyPatch) -> None:
    search = Mock(side_effect=[RESULT, RateLimited(300), RESULT])
    monkeypatch.setattr(baseline, "evaluate", search)
    with pytest.raises(RateLimited):
        baseline.execute(db, [ONE, TWO], TEXTS, DIGEST)
    run, status = db.execute("SELECT id, status FROM evaluation_runs").fetchone()
    assert status == "running"
    assert db.execute("SELECT instance_id FROM evaluation_results").fetchall() == [("one",)]
    data = baseline.execute(db, [ONE, TWO], TEXTS, DIGEST, resume=run)
    assert data["status"] == "completed"
    assert data["scored_metrics"]["acc_at_5"] == 0.5
    assert data["by_clue"]["file_path"]["scored"] == 1
    assert data["by_repository"]["sample/other"]["mrr"] == 0
    assert baseline.execute(db, [ONE, TWO], TEXTS, DIGEST, resume=run) == data
    assert search.call_count == 3
    assert search.call_args.args == (TWO, TEXTS["two"])
    assert db.execute("SELECT count(*) FROM retrieval_predictions").fetchone() == (4,)


def test_exclusions_and_errors_never_score_zero(
    db: psycopg.Connection, monkeypatch: pytest.MonkeyPatch,
) -> None:
    search = Mock(side_effect=GitHubError("GitHub request failed (HTTP 404)."))
    monkeypatch.setattr(baseline, "evaluate", search)
    data = baseline.execute(db, [Case(ONE.instance, ()), TWO], TEXTS, DIGEST)
    search.assert_called_once()
    assert data["coverage"] == {
        "expected": 2, "saved": 2, "scored": 0, "no_target": 1, "errors": 1, "pending": 0,
    }
    assert data["scored_metrics"]["acc_at_5"] is None
    assert "two" in data["errors"] and "one" in data["excluded"]


def test_resume_rejects_different_inputs(db: psycopg.Connection, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(baseline, "evaluate", Mock(side_effect=GitHubError("Network unavailable")))
    with pytest.raises(GitHubError):
        baseline.execute(db, [ONE, TWO], TEXTS, DIGEST)
    run = db.execute("SELECT id FROM evaluation_runs").fetchone()[0]
    with pytest.raises(ValueError, match="does not match"):
        baseline.execute(db, [ONE, TWO], TEXTS, "c" * 64, resume=run)
    db.execute("UPDATE evaluation_runs SET split_name = 'validation-pilot'")
    with pytest.raises(ValueError, match="does not match"):
        baseline.execute(db, [ONE, TWO], TEXTS, DIGEST, resume=run)
    assert db.execute("SELECT count(*) FROM evaluation_results").fetchone() == (0,)


def test_missing_query_before_start(db: psycopg.Connection) -> None:
    with pytest.raises(ValueError, match="one query"):
        baseline.execute(db, [ONE, TWO], {"one": "Sample data"}, DIGEST)
    assert db.execute("SELECT count(*) FROM evaluation_runs").fetchone() == (0,)


def test_groups_can_overlap() -> None:
    text = 'File "src/demo.py", line 5 in parse_widget()'
    assert set(clues(text)) == {"file_path", "traceback", "function_or_class"}
    assert clues("Unexpected output") == ["no_clue"]


def test_auto_resume_preserves_thirty_results(
    db: psycopg.Connection, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str],
) -> None:
    cases = [
        Case(Instance("sample/demo", f"sample-{i}", "a" * 40), ONE.changes)
        for i in range(1, 32)
    ]
    texts = {case.instance.instance_id: "Sample data" for case in cases}
    search = Mock(side_effect=[RESULT] * 30 + [RateLimited(2590), RESULT])
    monkeypatch.setattr(baseline, "evaluate", search)
    with pytest.raises(RateLimited):
        baseline.execute(db, cases, texts, DIGEST)
    run = db.execute("SELECT id FROM evaluation_runs").fetchone()[0]
    baseline.show_status(db)
    output = capsys.readouterr().out
    assert "30/31 saved" in output and f"--resume {run}" in output
    query = "SELECT id, run_id, instance_id FROM evaluation_results ORDER BY id"
    before = db.execute(query).fetchall()
    assert len(before) == 30

    data = baseline.execute(db, cases, texts, DIGEST, auto_resume=True)
    assert data["run_id"] == run and data["coverage"]["saved"] == 31
    assert db.execute(query).fetchall()[:30] == before
    assert search.call_count == 32
    assert search.call_args.args[0] == cases[-1]
    assert db.execute("SELECT count(*) FROM evaluation_runs").fetchone() == (1,)


def test_auto_resume_never_creates_or_guesses_a_run(db: psycopg.Connection) -> None:
    for expected in (0, 2):
        if expected:
            for _ in range(expected):
                start_run(db, **baseline.configuration(TEXTS, DIGEST))
        with pytest.raises(ValueError, match="--status"):
            baseline.execute(db, [ONE, TWO], TEXTS, DIGEST, auto_resume=True)
        assert db.execute("SELECT count(*) FROM evaluation_runs").fetchone() == (expected,)


def test_status_is_local_and_redacts_token(
    db: psycopg.Connection, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str],
) -> None:
    monkeypatch.setenv("GITHUB_TOKEN", "sample-secret")
    monkeypatch.setattr("sys.argv", ["baseline", "--status"])
    monkeypatch.setattr(baseline, "connect", lambda: nullcontext(db))
    monkeypatch.setattr(baseline, "load_cases", Mock(side_effect=AssertionError))
    monkeypatch.setattr(GitHubClient, "_get", Mock(side_effect=AssertionError))
    baseline.main()
    output = capsys.readouterr().out
    assert "configured (unverified)" in output and "sample-secret" not in output
    monkeypatch.delenv("GITHUB_TOKEN")
    assert not GitHubClient().token_configured


def test_cli_pause_shows_retry_time_and_actual_run_id(
    db: psycopg.Connection, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str],
) -> None:
    from hashlib import sha256

    digest = sha256(b"Sample data").hexdigest()
    run = start_run(db, **baseline.configuration(TEXTS, digest))
    monkeypatch.setattr("sys.argv", ["baseline", "--resume"])
    monkeypatch.setattr(baseline, "connect", lambda: nullcontext(Mock(execute=db.execute)))
    monkeypatch.setattr(baseline, "load_cases", lambda: [ONE, TWO])
    monkeypatch.setattr(baseline, "acquire", lambda dataset: (None, True))
    monkeypatch.setattr(baseline, "issue_text", lambda path, row: TEXTS[row.instance_id])
    monkeypatch.setattr(baseline, "MANIFEST", Mock(read_bytes=Mock(return_value=b"Sample data")))
    monkeypatch.setattr(baseline, "REPORTS", Mock())
    monkeypatch.setattr(baseline, "evaluate", Mock(side_effect=RateLimited(2590)))
    with pytest.raises(SystemExit) as stopped:
        baseline.main()
    output = capsys.readouterr()
    assert stopped.value.code == 1
    assert output.out.rstrip().endswith(f"--resume {run}")
    assert "2590 seconds" in output.err and "local time" in output.err
    assert db.execute("SELECT count(*) FROM evaluation_results").fetchone() == (0,)
