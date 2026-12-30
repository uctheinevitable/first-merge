"""Sample data with local CPU vectors and rollback-only PostgreSQL storage."""

from dataclasses import asdict
import json
from pathlib import Path
from unittest.mock import Mock
from zipfile import ZipFile

import psycopg
import pytest
import torch

from backend.index.embeddings import DIMENSION, JINA, MAX_TOKENS, Embedding, Role
from backend.index.fixed_chunks import FixedChunks
from backend.ingest.snapshot import Snapshot
from backend.retrieve.bm25 import Match
from ml.data.split import Instance
from ml.eval.dense_harness import measure_hybrid, measure_keywords, measure_retrieval
from ml.eval.dense_pilot import estimate, save_report


ROW = Instance("demo/project", "demo__project-1", "a" * 40)


@pytest.fixture
def source(tmp_path: Path) -> Snapshot:
    path = tmp_path / "sample.zip"
    with ZipFile(path, "w") as archive:
        prefix = f"project-{ROW.base_commit}/"
        archive.writestr(prefix + "parser.py", "def parse_widget(): pass\n")
        archive.writestr(prefix + "other.py", "def unrelated(): pass\n")
        archive.writestr(prefix + "README.md", "# parse_widget\n")
    return Snapshot(42, ROW.base_commit, path, True)


@pytest.fixture
def encoder() -> Mock:
    def passages(texts: list[str], role: Role) -> list[Embedding]:
        assert role == "passage"
        assert all("README.md" not in text for text in texts)
        return [Embedding(vector, MAX_TOKENS + 2, MAX_TOKENS) for _ in texts]

    vector = torch.zeros(DIMENSION)
    vector[0] = 1
    model = Mock()
    model.recipe = JINA
    model.model.device = torch.device("cpu")
    model.model.dtype = torch.float32
    model.encode_batch.side_effect = passages
    model.encode.return_value = Embedding(vector, MAX_TOKENS + 3, MAX_TOKENS)
    return model


def test_pilot_evidence_and_estimate(
    db: psycopg.Connection, source: Snapshot, tmp_path: Path, encoder: Mock,
) -> None:
    root = tmp_path / "scratch"
    progress = Mock()
    captured: list[Match] = []
    result = measure_hybrid(db, ROW, source, "parse_widget", encoder, root=root,
                            batch_size=1, progress=progress, capture=captured)
    assert [m.chunk_id for m in captured] == [p.chunk_id for p in result.predictions]
    assert "def parse_widget" in captured[0].content
    assert "def parse_widget" not in str(asdict(result))
    encoder.encode.assert_called_once_with("parse_widget", "query")
    progress.assert_called_once_with(2, 2)
    assert (result.files, result.sections, result.passages.chunks) == (3, 1, 2)
    assert result.passages.encoded == result.passages.batches == 2
    assert (result.passages.truncated, result.passages.omitted_tokens) == (2, 4)
    assert result.query_omitted == 3 and result.peak_allocated_bytes is None
    assert (result.bm25_hits, result.dense_hits, result.shared) == (1, 2, 1)
    assert result.predictions[0].path == "parser.py"
    assert all(size > 0 for size in result.storage_bytes.values())
    assert not list(root.iterdir())
    assert db.execute("SELECT to_regnamespace('evaluation_pilot')").fetchone() == (None,)

    budget = estimate(result, 3, 10000)
    assert budget["one_scratch_bytes"] == sum(result.storage_bytes.values())
    assert budget["retained_embedding_bytes_without_reuse"] == 3 * result.storage_bytes["embeddings"]
    assert budget["index_and_search_minutes"] == pytest.approx(
        3 * (result.index_seconds + result.search_ms / 1000) / 60
    )
    report = {"trial": asdict(result)}
    first = save_report(report, tmp_path)
    assert save_report(report, tmp_path) != first
    evidence = json.loads(first.read_text(encoding="utf-8"))
    assert evidence["trial"]["predictions"][0]["chunk_id"] == str(result.predictions[0].chunk_id)


def test_interrupted_embedding_cleans_up(
    db: psycopg.Connection, source: Snapshot, tmp_path: Path, encoder: Mock,
) -> None:
    root = tmp_path / "scratch"
    encoder.encode_batch.side_effect = RuntimeError("interrupted")
    with pytest.raises(RuntimeError, match="interrupted"):
        measure_hybrid(db, ROW, source, "parse_widget", encoder, root=root, batch_size=4)
    assert not list(root.iterdir())
    assert db.execute("SELECT current_schema()").fetchone() == ("sync_test",)
    assert db.execute("SELECT to_regnamespace('evaluation_pilot')").fetchone() == (None,)


def test_invalid_batch_never_indexes(
    db: psycopg.Connection, source: Snapshot, tmp_path: Path, encoder: Mock,
) -> None:
    with pytest.raises(ValueError, match="positive"):
        measure_hybrid(db, ROW, source, "parse_widget", encoder, root=tmp_path, batch_size=0)
    encoder.encode_batch.assert_not_called()


def test_dense_only_reuses_passages_but_rebuilds_search_index(
    db: psycopg.Connection, source: Snapshot, tmp_path: Path, encoder: Mock,
) -> None:
    for expected in (2, 0):
        trial = measure_retrieval(
            db, ROW, source, "parse_widget", encoder, root=tmp_path / "scratch",
            batch_size=4, method="dense", embedding_root=tmp_path / "passages",
        )
        assert trial.passages.encoded == expected
        assert trial.bm25_hits == trial.bm25_seconds == trial.storage_bytes["bm25"] == 0
        assert trial.dense_hits == len(trial.predictions) == 2
        assert trial.predictions[0].score == pytest.approx(1.0)
        assert trial.storage_bytes["qdrant"] > 0
    assert encoder.encode_batch.call_count == 1


def test_keyword_only_indexes_fixed_code_without_vectors(
    db: psycopg.Connection, source: Snapshot, tmp_path: Path,
) -> None:
    tokenizer = Mock(side_effect=lambda text, **kwargs: {"offset_mapping": [(0, len(text))]})
    root = tmp_path / "scratch"
    trial = measure_keywords(db, ROW, source, "parse_widget", root=root, fixed=FixedChunks(tokenizer))
    assert trial.passages.chunks == 2 and trial.passages.encoded == 0
    assert trial.peak_allocated_bytes is None and trial.vector_seconds == 0
    assert [item.path for item in trial.predictions] == ["parser.py"]
    assert not list(root.iterdir())
