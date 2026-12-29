"""Reuse local vectors across snapshots without reusing paths or citation metadata."""

from dataclasses import dataclass
from hashlib import sha256
import json
from pathlib import Path
from struct import Struct
from tempfile import NamedTemporaryFile

import torch

from backend.index.embeddings import (
    DIMENSION, MAX_TOKENS, MODEL, PROMPTS, REVISION, Embedding, JinaEncoder, Role,
)


ROOT = Path(__file__).resolve().parents[2] / "caches" / "embeddings"
# Fixed-size little-endian records hold the original length and normalized vector.
# No Python objects or executable serialization are read from the cache.
RECORD = Struct(f"<Q{DIMENSION}f")


@dataclass(frozen=True)
class BatchResult:
    """Counts refer to unique keys. Items preserve repeated inputs and order."""

    items: list[Embedding]
    hits: int
    misses: int
    batches: int

    @property
    def duplicates(self) -> int:
        return len(self.items) - self.hits - self.misses


def embedding_key(text: str, role: Role, precision: str) -> str:
    """Identify the same input and encoder settings in both vector caches."""
    # Bump the version for changes to tokenization, pooling or record layout.
    # Hash the full text so truncated inputs still report their own token counts.
    fields = ["last-l2-v1", MODEL, REVISION, DIMENSION, MAX_TOKENS, precision,
              role, PROMPTS[role], text]
    return sha256(json.dumps(fields, separators=(",", ":")).encode()).hexdigest()


def _read(path: Path) -> Embedding | None:
    try:
        with path.open("rb") as stream:
            data = stream.read(32 + RECORD.size + 1)
    except FileNotFoundError:
        return None
    digest, payload = data[:32], data[32:]
    if len(payload) != RECORD.size or digest != sha256(path.stem.encode() + payload).digest():
        return None
    total, *values = RECORD.unpack(payload)
    vector = torch.tensor(values, dtype=torch.float32)
    if not total or not torch.isclose(vector.norm(), torch.tensor(1.0, dtype=torch.float32)):
        return None
    return Embedding(vector, total, min(total, MAX_TOKENS))


def _write(path: Path, item: Embedding) -> None:
    payload = RECORD.pack(item.total_tokens, *item.vector.tolist())
    digest = sha256(path.stem.encode() + payload).digest()
    path.parent.mkdir(parents=True, exist_ok=True)
    # Close before replacing on Windows. A failed batch leaves earlier entries usable.
    stream = NamedTemporaryFile(dir=path.parent, delete=False)
    temp = Path(stream.name)
    try:
        with stream:
            stream.write(digest + payload)
        temp.replace(path)
    finally:
        temp.unlink(missing_ok=True)


def cached_embeddings(
    encoder: JinaEncoder, texts: list[str], role: Role, *, batch_size: int = 4, root: Path = ROOT,
) -> BatchResult:
    """Encode unique misses in bounded batches. Treat returned vectors as read-only.

    Damaged records are rebuilt. Permission and disk errors propagate so a failed
    cache cannot silently turn a long evaluation into repeated inference.
    """
    if batch_size < 1:
        raise ValueError("Batch size must be positive.")
    if role not in PROMPTS or any(not text.strip() for text in texts):
        raise ValueError("Expected a nonempty query or passage.")
    precision = str(encoder.model.dtype)
    keys = [embedding_key(text, role, precision) for text in texts]
    unique = dict(zip(keys, texts, strict=True))
    found: dict[str, Embedding] = {}
    missing: list[str] = []
    for key in unique:
        item = _read(root / key[:2] / f"{key}.bin")
        if item is None:
            missing.append(key)
        else:
            found[key] = item

    batches = 0
    for start in range(0, len(missing), batch_size):
        group = missing[start:start + batch_size]
        items = encoder.encode_batch([unique[key] for key in group], role)
        batches += 1
        for key, item in zip(group, items, strict=True):
            _write(root / key[:2] / f"{key}.bin", item)
            found[key] = item
    return BatchResult([found[key] for key in keys], len(unique) - len(missing),
                       len(missing), batches)
