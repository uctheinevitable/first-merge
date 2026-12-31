"""Sample data for frozen validation replay. No database, downloads or model weights."""

from contextlib import nullcontext
from dataclasses import asdict, replace
from hashlib import sha256
from functools import partial
import json
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock
from zipfile import ZipFile

import pytest

from backend.index.chunk_cache import cached_chunks
from backend.index.fixed_chunks import FixedChunks
from backend.ingest.snapshot import Snapshot
from database.queries.evaluation import Prediction
from ml.data.history import Case
from ml.data.patches import Change
from ml.data.split import Instance
from ml.train import validation_cache as cache


type Sample = tuple[cache.Shortlist, Snapshot, FixedChunks]


@pytest.fixture
def sample(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Sample:
    """Two overlapping windows have the same path and line numbers but distinct IDs."""
    row = Instance("sample/repo", "sample-1", "a" * 40)
    data = b"x" * 480 + b"y" * 20
    tokenizer = Mock(return_value={"offset_mapping": [(i, i + 1) for i in range(len(data))]})
    fixed = FixedChunks(tokenizer)
    snapshot = Snapshot(1, row.base_commit, tmp_path / "sample.zip", True)
    with ZipFile(snapshot.archive, "w") as archive:
        archive.writestr(f"repo-{row.base_commit}/fix.py", data)
    local_chunks = partial(cached_chunks, root=tmp_path / "chunks")
    monkeypatch.setattr(cache, "cached_chunks", local_chunks)
    chunks = local_chunks(1, row.base_commit, "fix.py", data, fixed=fixed).chunks
    predictions = tuple(Prediction(item.chunk_id, "fix.py", 1, 1, 1.0 / rank)
                        for rank, item in enumerate(reversed(chunks), 1))
    ranking = cache.Shortlist(row, "Sample data", ("fix.py",), 2.0, predictions)
    cases = [Case(replace(row, instance_id="excluded"), ()),
             Case(row, (Change("fix.py", None, (1,)),))]
    manifest = tmp_path / "split.json"
    manifest.write_text(json.dumps({"validation": [asdict(c.instance) for c in cases]}), encoding="utf-8")
    digest = sha256(manifest.read_bytes()).hexdigest()
    monkeypatch.setattr(cache, "MANIFEST", manifest)
    monkeypatch.setattr(cache, "frozen_queries", lambda: (digest, {"sample-1": ranking.issue}))
    monkeypatch.setattr(cache, "cached_split", lambda dataset: tmp_path)
    monkeypatch.setattr(cache, "cases_from_instances", lambda path, rows: cases)
    monkeypatch.setattr(cache, "connect", lambda: nullcontext(Mock()))
    settings = {"chunkers": {".py": cache.VERSION}, "depth": cache.DEPTH,
                "model": cache.JINA.model, "revision": cache.JINA.revision, "passage": "path plus code"}
    identities = {"excluded": (row.repo, row.base_commit, [], "no_target"),
                  "sample-1": (row.repo, row.base_commit, ["fix.py"], "scored")}
    scored = {"sample-1": SimpleNamespace(score=SimpleNamespace(candidate_hits_at_50=1))}
    monkeypatch.setattr(cache, "hybrid_orders", Mock(return_value=(
        settings, identities, scored, {"sample-1": list(predictions)}, {"sample-1": 2.0},
    )))
    monkeypatch.setattr(cache, "cached_snapshot", lambda case: snapshot)
    monkeypatch.setattr(cache.JinaEncoder, "load_tokenizer", Mock(return_value=tokenizer))
    return ranking, snapshot, fixed


def test_original_order_and_cache_reuse(sample: Sample, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    directory = tmp_path / "validation"
    issues, report = cache.load_validation(directory)
    assert issues[0].passages == ("fix.py\n" + "x" * 64 + "y" * 20, "fix.py\n" + "x" * 480)
    assert report["positions"] == 2 and report["excluded"] == 1
    assert report["cache_hits"] == 0 and report["candidates"] == 2
    assert report["hybrid"]["mrr"] == 1.0
    assert (directory / "0002.json").exists()
    monkeypatch.setattr(cache, "cached_snapshot", Mock(side_effect=AssertionError))
    monkeypatch.setattr(cache.JinaEncoder, "load_tokenizer", Mock(side_effect=AssertionError))
    assert cache.load_validation(directory) == (issues, {**report, "cache_hits": 1})


def test_reject_reordered_or_corrupt_record(sample: Sample, tmp_path: Path) -> None:
    ranking, _, _ = sample
    cache.load_validation(tmp_path)
    path = tmp_path / "0002.json"
    with pytest.raises(ValueError, match="Invalid validation"):
        cache.read_issue(path, replace(ranking, predictions=ranking.predictions[::-1]))
    envelope = json.loads(path.read_bytes())
    envelope["record"]["passages"].reverse()
    path.write_text(json.dumps(envelope), encoding="utf-8")
    with pytest.raises(ValueError, match="Invalid validation"):
        cache.load_validation(tmp_path)


def test_require_original_commit_and_citations(sample: Sample) -> None:
    ranking, snapshot, fixed = sample
    first = ranking.predictions[0]
    with pytest.raises(ValueError, match="commit"):
        cache.recover(ranking, replace(snapshot, commit_sha="b" * 40), fixed)
    with pytest.raises(ValueError, match="citation"):
        cache.recover(replace(ranking, predictions=(replace(first, end_line=2),)), snapshot, fixed)
    with pytest.raises(ValueError, match="duplicate"):
        cache.recover(replace(ranking, predictions=(first, first)), snapshot, fixed)
    with pytest.raises(ValueError, match="Missing"):
        cache.recover(replace(ranking, predictions=(replace(first, path="missing.py"),)), snapshot, fixed)


def test_reject_changed_labels_and_order(sample: Sample) -> None:
    _, identities, _, orders, _ = cache.hybrid_orders.return_value
    orders["sample-1"].reverse()
    with pytest.raises(ValueError, match="hybrid score or order"):
        cache.source_orders()
    identities["sample-1"][2].append("another.py")
    with pytest.raises(ValueError, match="labels changed"):
        cache.source_orders()

