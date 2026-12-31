"""Freeze the original hybrid shortlist and verified pre-fix passages for validation."""

from dataclasses import asdict, dataclass
from hashlib import sha256
import json
from math import isfinite
from pathlib import Path

import duckdb
import psycopg

from backend.index.chunk_cache import cached_chunks
from backend.index.embeddings import JINA, JinaEncoder
from backend.index.fixed_chunks import FixedChunks, VERSION
from backend.ingest.github import GitHubError
from backend.ingest.snapshot import Snapshot
from backend.retrieve.fusion import DEPTH
from database.connection import connect
from database.queries.evaluation import Prediction
from ml.data.benchmarks import DATASETS, cached_split
from ml.data.history import Case, cases_from_instances
from ml.data.split import MANIFEST, Instance, freeze_manifest
from ml.data.training_store import ROOT, encode
from ml.eval.metrics import score_issue, summarize
from ml.eval.traceback_boost import frozen_queries, hybrid_orders
from ml.eval.verify import cached_snapshot


RUN = 8
DIRECTORY = ROOT.parent / "validation-run-8-v1"


@dataclass(frozen=True, slots=True)
class Shortlist:
    """Keep labels outside model inputs. Tuple order is the original hybrid rank."""

    instance: Instance
    issue: str
    targets: tuple[str, ...]
    search_ms: float
    predictions: tuple[Prediction, ...]

    def metadata(self) -> dict:
        """Bind the cache to the exact query, citations, scores and frozen targets."""
        return {
            "instance": asdict(self.instance), "issue": self.issue, "targets": list(self.targets),
            "search_ms": self.search_ms,
            "predictions": [{**asdict(p), "chunk_id": str(p.chunk_id)} for p in self.predictions],
        }


@dataclass(frozen=True, slots=True)
class ValidationIssue:
    """Pass only ranking.issue and passages to the reranker."""

    ranking: Shortlist
    passages: tuple[str, ...]


def source_orders() -> tuple[str, list[Case], dict[str, Shortlist]]:
    """Check the split and labels independently of PostgreSQL before accessing ZIPs."""
    digest, texts = frozen_queries()
    manifest = MANIFEST.read_bytes()
    if sha256(manifest).hexdigest() != digest:
        raise ValueError("Validation manifest changed during review")
    instances = [Instance(**row) for row in json.loads(manifest)["validation"]]
    cases = cases_from_instances(cached_split(DATASETS[0]), instances)
    with connect() as conn:
        conn.execute("SET TRANSACTION ISOLATION LEVEL REPEATABLE READ, READ ONLY")
        settings, identities, scored, orders, times = hybrid_orders(conn, RUN, digest, texts)
    if (settings["chunkers"][".py"] != VERSION or settings["depth"] != DEPTH
            or settings["model"] != JINA.model or settings["revision"] != JINA.revision
            or settings["passage"] != "path plus code"):
        raise ValueError("Run 8 differs from the fixed-window Jina retrieval recipe")

    rankings = {}
    for case in cases:
        row = case.instance
        key = row.instance_id
        targets = sorted({change.path for change in case.targets})
        expected = (row.repo, row.base_commit.lower(), targets, "scored" if targets else "no_target")
        if case.error or identities[key] != expected:
            raise ValueError(f"Validation identity, outcome or labels changed for {key}")
        if not targets:
            continue
        predictions = tuple(orders[key])
        if (any(not isfinite(p.score) or p.score <= 0 for p in predictions)
                or predictions != tuple(sorted(predictions, key=lambda p: (-p.score, p.chunk_id)))):
            raise ValueError(f"Invalid hybrid score or order for {key}")
        paths = [p.path for p in predictions]
        score = score_issue(targets, paths, candidate_chunks=paths, latency_ms=times[key])
        if score is None or score.candidate_hits_at_50 != scored[key].score.candidate_hits_at_50:
            raise ValueError(f"Candidate coverage changed for {key}")
        rankings[key] = Shortlist(row, texts[key], tuple(targets), times[key], predictions)
    if rankings.keys() != scored.keys():
        raise ValueError("Scored validation IDs changed")
    return digest, cases, rankings


def recover(ranking: Shortlist, snapshot: Snapshot, fixed: FixedChunks) -> tuple[str, ...]:
    """Rebuild only requested files. Token offsets distinguish windows sharing lines."""
    if snapshot.commit_sha != ranking.instance.base_commit.lower():
        raise ValueError("Wrong validation commit")
    wanted = {p.chunk_id: p for p in ranking.predictions}
    if not 1 <= len(wanted) <= DEPTH or len(wanted) != len(ranking.predictions):
        raise ValueError("Empty, oversized or duplicate candidate list")
    paths = {p.path for p in wanted.values()}
    found = {}
    for path, data in snapshot.files():
        if path not in paths:
            continue
        chunks = cached_chunks(snapshot.repository_id, snapshot.commit_sha, path, data, fixed=fixed)
        for item in chunks.chunks:
            prediction = wanted.get(item.chunk_id)
            if prediction is None:
                continue
            src = item.source
            if (src.path, src.start_line, src.end_line) != (
                prediction.path, prediction.start_line, prediction.end_line
            ):
                raise ValueError("Validation citation differs from the saved range")
            found[item.chunk_id] = f"{src.path}\n{src.content}"
    if found.keys() != wanted.keys():
        raise ValueError(f"Missing or changed validation windows for {ranking.instance.instance_id}")
    return tuple(found[p.chunk_id] for p in ranking.predictions)


def read_issue(path: Path, ranking: Shortlist) -> tuple[ValidationIssue, str]:
    """Reject corruption and changes in rank even when the set of paths is unchanged."""
    data = path.read_bytes()
    envelope = json.loads(data)
    record = envelope["record"]
    passages = record["passages"]
    if (sha256(encode(record)).hexdigest() != envelope["sha256"]
            or record["ranking"] != ranking.metadata() or not isinstance(passages, list)
            or len(passages) != len(ranking.predictions)
            or any(not isinstance(text, str) or not text.startswith(p.path + "\n")
                   for text, p in zip(passages, ranking.predictions, strict=True))):
        raise ValueError(f"Invalid validation cache entry: {path}")
    return ValidationIssue(ranking, tuple(passages)), sha256(data).hexdigest()


def load_validation(directory: Path = DIRECTORY) -> tuple[tuple[ValidationIssue, ...], dict]:
    """Prepare once before training. Reuse checked issues in memory across epochs."""
    digest, cases, rankings = source_orders()
    fixed = None
    issues = []
    hits = 0
    scores = []
    entries = []
    for position, case in enumerate(cases, 1):
        key = case.instance.instance_id
        if key not in rankings:
            entries.append([key, "no_target"])
            scores.append(None)
            continue
        ranking = rankings[key]
        path = directory / f"{position:04d}.json"
        if path.exists():
            hits += 1
        else:
            if fixed is None:
                fixed = FixedChunks(JinaEncoder.load_tokenizer(offline=True))
            passages = recover(ranking, cached_snapshot(case), fixed)
            record = {"ranking": ranking.metadata(), "passages": passages}
            envelope = {"record": record, "sha256": sha256(encode(record)).hexdigest()}
            freeze_manifest(encode(envelope), path)
        issue, checksum = read_issue(path, ranking)
        issues.append(issue)
        entries.append([key, checksum])
        paths = [p.path for p in ranking.predictions]
        scores.append(score_issue(ranking.targets, paths, candidate_chunks=paths,
                                  latency_ms=ranking.search_ms))

    manifest = {"run": RUN, "split_sha256": digest, "chunker": VERSION, "entries": entries}
    checksum = freeze_manifest(encode(manifest), directory / "manifest.json")
    return tuple(issues), {
        "run": RUN, "positions": len(cases), "scored": len(issues),
        "excluded": len(cases) - len(issues), "cache_hits": hits,
        "candidates": sum(len(issue.passages) for issue in issues),
        "validation_sha256": checksum, "hybrid": asdict(summarize(scores)),
    }


if __name__ == "__main__":
    try:
        _, report = load_validation()
        print(json.dumps(report, indent=2))
    except psycopg.Error as error:
        raise SystemExit(f"Validation database read failed ({error.sqlstate or type(error).__name__})")
    except (OSError, ValueError, TypeError, KeyError, GitHubError, duckdb.Error) as error:
        raise SystemExit(f"Validation cache stopped: {error}") from error
