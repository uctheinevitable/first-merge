"""Sample data with real local Qdrant and fixed CPU vectors. No model downloads."""

from contextlib import nullcontext
from pathlib import Path
from unittest.mock import Mock
from uuid import UUID

import psycopg
import pytest
import torch

from backend.index.embeddings import BGE, DIMENSION, JINA, Embedding, Role
from backend.index.vector_store import open_code_index
from backend.retrieve import dense, hybrid
from database.queries import indexing, retrieval


def _vector(axis: int = 0) -> Embedding:
    vector = torch.zeros(DIMENSION)
    vector[axis] = 1
    return Embedding(vector, 1, 1)


@pytest.fixture
def encoder() -> Mock:
    def passages(texts: list[str], role: Role) -> list[Embedding]:
        assert role == "passage"
        return [_vector(1 if text == "other" else 0) for text in texts]

    stub = Mock()
    stub.recipe = JINA
    stub.model.dtype = torch.float32
    stub.encode_batch.side_effect = passages
    stub.encode.return_value = _vector()
    return stub


def test_models_isolate_both_embedding_and_vector_indexes(encoder: Mock, tmp_path: Path) -> None:
    rows = [(UUID(int=1), "same")]
    cache = tmp_path / "vectors"
    with open_code_index(encoder, rows, root=tmp_path, cache_root=cache) as index:
        assert not index.reused
    encoder.recipe = BGE
    item = Embedding(_vector().vector[:384], 1, 1)
    encoder.encode_batch.side_effect = None
    encoder.encode_batch.return_value = [item]
    with open_code_index(encoder, rows, root=tmp_path, cache_root=cache) as index:
        assert not index.reused
        assert index.rank(item)[0][0] == rows[0][0]
    assert encoder.encode_batch.call_count == 2
    assert len(list(cache.rglob("*.bin"))) == 2


def test_reopen_and_rank_ties_across_limit(encoder: Mock, tmp_path: Path) -> None:
    rows = [(UUID(int=i), "same") for i in range(6, 0, -1)] + [(UUID(int=7), "other")]
    for reused in (False, True):
        with open_code_index(encoder, rows, root=tmp_path, cache_root=tmp_path / "cache") as index:
            assert index.reused is reused
            assert [key.int for key, _ in index.rank(_vector(), 2)] == [1, 2]
            assert index.rank(_vector(1))[0][0].int == 7
            assert index.rank(_vector(), 0) == []
    encoder.encode_batch.assert_called_once_with(["same", "other"], "passage")


def test_removed_chunks_cannot_leak_between_snapshots(encoder: Mock, tmp_path: Path) -> None:
    rows = [(UUID(int=1), "same"), (UUID(int=2), "other")]
    with open_code_index(encoder, rows, root=tmp_path, cache_root=tmp_path / "cache") as index:
        assert index.rank(_vector())[0][0].int == 1
    with open_code_index(encoder, rows[1:], root=tmp_path, cache_root=tmp_path / "cache") as index:
        assert [key.int for key, _ in index.rank(_vector())] == [2]
    assert encoder.encode_batch.call_count == 1


def test_empty_and_duplicate_ids(encoder: Mock, tmp_path: Path) -> None:
    with open_code_index(encoder, [], root=tmp_path) as index:
        assert index.rank(_vector()) == []
    with pytest.raises(ValueError, match="unique"):
        with open_code_index(encoder, [(UUID(int=1), "code")] * 2, root=tmp_path):
            pytest.fail("Duplicate IDs must be rejected before indexing.")
    encoder.encode_batch.assert_not_called()


def test_issue_to_citation(
    db: psycopg.Connection, tmp_path: Path, encoder: Mock, monkeypatch: pytest.MonkeyPatch,
) -> None:
    # Both reads must share the rollback-only test schema, never the live database.
    monkeypatch.setattr(dense, "connect", lambda: nullcontext(db))
    sid = indexing.begin_snapshot(db, 42, "demo/project", "a" * 40)
    db.execute("""
        INSERT INTO issues (github_id, repository_id, number, title, body, state,
                            labels, assignees, created_at, updated_at)
        VALUES (1, 42, 7, 'Parse', 'Bad config', 'open', '{}', '{}', now(), now())
    """)
    with pytest.raises(ValueError, match="Sync open issues"):
        retrieval.smallest_search(db)
    file_id = indexing.save_file(db, sid, "main.py", "c" * 64, "v1")
    db.execute(indexing.INSERT_CODE, (file_id, UUID(int=1), "parse", 3, 4,
                                     "e" * 64, "def parse():\n    pass"))
    assert retrieval.smallest_search(db) == (sid, 7)
    result = dense.retrieve_issue(encoder, sid, 7, root=tmp_path, cache_root=tmp_path / "cache")
    encoder.encode.assert_called_once_with("Parse\nBad config", "query")
    assert result.issue.commit_sha == "a" * 40
    assert result.matches[0].location == retrieval.Location("main.py", "parse", 3, 4)
    assert result.matches[0].chunk_id == UUID(int=1)
    with pytest.raises(ValueError, match="changed"):
        dense.citations(sid, result.issue, [(UUID(int=99), 0.5)])


def test_hybrid_preserves_same_file_chunks_and_full_candidates(
    db: psycopg.Connection, tmp_path: Path, encoder: Mock, monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """Exercise both local indexes and resolve citations in the isolated test schema."""
    for module in (dense, hybrid):
        monkeypatch.setattr(module, "connect", lambda: nullcontext(db))
    sid = indexing.begin_snapshot(db, 42, "demo/project", "a" * 40)
    db.execute("""
        INSERT INTO issues (github_id, repository_id, number, title, body, state,
                            labels, assignees, created_at, updated_at)
        VALUES (1, 42, 7, 'Parse', 'Bad config', 'open', '{}', '{}', now(), now())
    """)
    file_id = indexing.save_file(db, sid, "main.py", "c" * 64, "v1")
    for i, name in enumerate(("other", "parse"), 1):
        db.execute(indexing.INSERT_CODE, (file_id, UUID(int=i), name, i, i,
                                         str(i) * 64, f"def {name}(): pass"))
    result = hybrid.retrieve_issue(
        encoder, sid, 7, bm25_root=tmp_path / "bm25", vector_root=tmp_path / "vectors",
        cache_root=tmp_path / "cache",
    )
    encoder.encode.assert_called_once_with("Parse\nBad config", "query")
    assert (result.bm25_count, result.dense_count, result.overlap) == (1, 2, 1)
    assert [hit.chunk_id.int for hit in result.ranking] == [2, 1]
    hybrid.show(result, limit=1)
    output = capsys.readouterr().out
    assert "L2-L2" in output and "L1-L1" not in output
    assert [match.location.start_line for match in result.matches] == [2, 1]
