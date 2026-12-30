"""Persist one local Qdrant code collection per ordered set of embedded chunks."""

from collections.abc import Callable
from contextlib import closing, contextmanager
from dataclasses import dataclass
from hashlib import sha256
from pathlib import Path
from typing import Iterator
from uuid import UUID

from qdrant_client import QdrantClient, models

from backend.index.embedding_cache import ROOT as EMBEDDINGS, BatchResult, cached_embeddings, embedding_key
from backend.index.embeddings import Embedding, LocalEncoder


ROOT = Path(__file__).resolve().parents[2] / "caches" / "qdrant"
CODE = "code"


@dataclass(frozen=True)
class CodeIndex:
    """The client is valid only inside open_code_index's exclusive local session."""

    client: QdrantClient
    size: int
    reused: bool

    def rank(self, query: Embedding, limit: int = 50) -> list[tuple[UUID, float]]:
        """Return best cosine scores, breaking ties by UUID even across the cutoff."""
        if limit <= 0 or not self.size:
            return []
        depth = min(limit + 1, self.size)
        while True:
            points = self.client.query_points(
                collection_name=CODE, query=query.vector.tolist(), limit=depth,
                with_payload=False, with_vectors=False,
            ).points
            ranked = sorted(
                ((UUID(str(point.id)), point.score) for point in points),
                key=lambda hit: (-hit[1], hit[0]),
            )
            if len(ranked) != depth:
                raise RuntimeError("Incomplete local code index.")
            if depth == self.size or ranked[limit - 1][1] != ranked[-1][1]:
                return ranked[:limit]
            depth = min(self.size, depth * 2)


@contextmanager
def open_code_index(
    encoder: LocalEncoder, rows: list[tuple[UUID, str]], *,
    root: Path = ROOT, cache_root: Path = EMBEDDINGS, batch_size: int = 4,
    on_batch: Callable[[BatchResult], None] | None = None,
) -> Iterator[CodeIndex]:
    """Build or reopen an isolated index. Rows contain UUID and path-prefixed code.

    Unchanged chunks can share UUIDs across commits. Hash the entire membership
    so removing a chunk cannot leave it searchable in a newer snapshot. The
    optional observer sees each stored group during builds only, never on reuse.
    """
    if batch_size < 1 or len({key for key, _ in rows}) != len(rows):
        raise ValueError("Expected a positive batch size and unique chunk IDs.")
    digest = sha256(b"code-cosine-v1")
    if not rows:
        digest.update(encoder.recipe.model.encode())
    for key, text in rows:
        digest.update(key.bytes)
        digest.update(embedding_key(text, "passage", str(encoder.model.dtype), encoder.recipe).encode())
    folder = root / digest.hexdigest()
    folder.mkdir(parents=True, exist_ok=True)
    # Local Qdrant locks this folder. Close it even if inference or search fails.
    with closing(QdrantClient(path=str(folder))) as client:
        exists = client.collection_exists(CODE)
        if not exists:
            client.create_collection(
                collection_name=CODE,
                vectors_config=models.VectorParams(size=encoder.recipe.dimensions,
                                                   distance=models.Distance.COSINE),
            )
        count = client.count(collection_name=CODE, exact=True).count
        reused = exists and count == len(rows)
        if not reused:
            # Upserts are idempotent after interruption. Bound host memory separately
            # from the smaller inference batches on the GPU.
            for start in range(0, len(rows), 128):
                group = rows[start:start + 128]
                result = cached_embeddings(
                    encoder, [text for _, text in group], "passage",
                    root=cache_root, batch_size=batch_size,
                )
                points = [
                    models.PointStruct(id=str(key), vector=item.vector.tolist())
                    for (key, _), item in zip(group, result.items, strict=True)
                ]
                client.upsert(collection_name=CODE, points=points, wait=True)
                if on_batch is not None:
                    on_batch(result)
            if client.count(collection_name=CODE, exact=True).count != len(rows):
                raise RuntimeError("Incomplete local code index after indexing.")
        yield CodeIndex(client, len(rows), reused)
