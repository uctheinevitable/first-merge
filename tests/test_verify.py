"""Sample data. Exercise consistency checks without contacting GitHub or changing real runs."""

from dataclasses import replace
from pathlib import Path
from uuid import UUID
from zipfile import ZipFile

import psycopg
import pytest

from database.queries.evaluation import Prediction, finish_run, save_result, start_run
from ml.data.benchmarks import DATASETS, cached_split
from ml.data.history import Case
from ml.data.patches import Change
from ml.data.split import Instance
from ml.eval.baseline import configuration
from ml.eval.evidence import check_run
from ml.eval.harness import measure
from ml.eval.verify import cached_snapshot, compare_ranking


ONE = Instance("sample/project", "sample-1", "a" * 40)
TWO = Instance("sample/project", "sample-2", "b" * 40)
CASES = [Case(ONE, (Change("parser.py", None),)), Case(TWO, ())]
HIT = Prediction(UUID(int=1), "parser.py", 1, 2, 1.0)
CONFIG = configuration({"sample-1": "parse_widget()", "sample-2": "Sample data"}, "c" * 64)


@pytest.fixture
def trial(db: psycopg.Connection) -> int:
    run = start_run(db, **CONFIG)
    save_result(db, run, ONE, targets=("parser.py",), candidates=(HIT,), final=(HIT,), latency_ms=1)
    save_result(db, run, TWO, targets=())
    finish_run(db, run)
    return run


def test_scored_and_excluded_positions(db: psycopg.Connection, trial: int) -> None:
    assert check_run(db, trial, CASES, CONFIG) == {ONE.instance_id: (HIT,)}


@pytest.mark.parametrize("statement, reason", [
    ("UPDATE evaluation_runs SET seed = 7", "seed"),
    ("UPDATE evaluation_results SET target_paths = ARRAY['wrong.py'] WHERE outcome = 'scored'",
     "targets differ"),
    ("DELETE FROM retrieval_predictions WHERE stage = 'candidate'", "rankings differ"),
    ("DELETE FROM retrieval_predictions", "metrics disagree"),
    ("DELETE FROM evaluation_results WHERE outcome = 'no_target'", "Saved instances"),
])
def test_inconsistent_evidence_rejected(
    db: psycopg.Connection, trial: int, statement: str, reason: str,
) -> None:
    # All statements are fixed fixtures inside the rollback-only test schema.
    db.execute(statement)
    with pytest.raises(ValueError, match=reason):
        check_run(db, trial, CASES, CONFIG)


def test_replay_compares_chunks_even_when_file_order_is_unchanged() -> None:
    other = replace(HIT, chunk_id=UUID(int=2), start_line=2)
    compare_ranking("sample", (HIT,), (replace(HIT, score=1.0000001),))
    for changed in ((other, HIT), (replace(HIT, end_line=3), other), (replace(HIT, score=2), other)):
        with pytest.raises(ValueError, match="rank 1"):
            compare_ranking("sample", (HIT, other), changed)
    with pytest.raises(ValueError, match="count changed"):
        compare_ranking("sample", (HIT,), ())


def test_missing_inputs_do_not_trigger_downloads(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="cached split"):
        cached_split(DATASETS[0], tmp_path)
    with pytest.raises(ValueError, match="found 0"):
        cached_snapshot(CASES[0], tmp_path)
    assert not list(tmp_path.iterdir())


def test_repeat_fresh_indexes_from_cached_zip(db: psycopg.Connection, tmp_path: Path) -> None:
    directory = tmp_path / "42"
    directory.mkdir()
    with ZipFile(directory / f"{ONE.base_commit}.zip", "w") as archive:
        root = f"project-{ONE.base_commit}/"
        archive.writestr(root + "parser.py", "def parse_widget(): pass\n")
        archive.writestr(root + "other.py", "def unrelated(): pass\n")
    snapshot = cached_snapshot(CASES[0], tmp_path)
    first = measure(db, ONE, snapshot, "parse_widget", root=tmp_path)
    second = measure(db, ONE, snapshot, "parse_widget", root=tmp_path)
    assert first.predictions and first.predictions[0].path == "parser.py"
    compare_ranking(ONE.instance_id, first.predictions, second.predictions)
    assert db.execute("SELECT to_regnamespace('evaluation_pilot')").fetchone() == (None,)
