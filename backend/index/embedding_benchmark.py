"""Measure a small cold and warm cache run with an already loaded local model."""

import argparse
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter

import torch

from backend.index.embedding_cache import cached_embeddings
from backend.index.embeddings import JinaEncoder


def benchmark(encoder: JinaEncoder, batch_size: int = 4) -> None:
    """Report end-to-end sample throughput, including cache I/O but excluding model load."""
    snippets = [
        "return sum(prices)",
        "def unique(items):\n    return list(dict.fromkeys(items))",
        "if user is None:\n    raise ValueError('missing user')",
        "return path.read_text(encoding='utf-8')",
        "return sorted(names)",
        "return sum(prices)",
    ]
    print("Sample data | 6 inputs, 5 unique | batch size", batch_size)
    device = encoder.model.device
    # Warm up the model and establish a reference for the shortest padded input.
    reference = encoder.encode(snippets[0], "passage")
    with TemporaryDirectory() as folder:
        root = Path(folder)
        for label in ("cold", "warm"):
            if device.type == "cuda":
                torch.cuda.synchronize(device)
                torch.cuda.reset_peak_memory_stats(device)
            start = perf_counter()
            result = cached_embeddings(encoder, snippets, "passage", batch_size=batch_size, root=root)
            if device.type == "cuda":
                torch.cuda.synchronize(device)
            seconds = perf_counter() - start
            # Peak includes resident model tensors, even on a cache hit.
            peak = (f"{torch.cuda.max_memory_allocated(device) / 2**20:.1f} MiB"
                    if device.type == "cuda" else "n/a")
            print(f"{label}: hits={result.hits} misses={result.misses} "
                  f"duplicates={result.duplicates} batches={result.batches}")
            print(f"{seconds * 1000:.2f} ms | {len(snippets) / seconds:.1f} inputs/s | "
                  f"peak allocated VRAM {peak}")
            vectors = torch.stack([item.vector for item in result.items])
            if label == "cold":
                original = vectors
                print(f"Single vs batched cosine: {torch.dot(reference.vector, vectors[0]):.6f}")
            elif result.misses or not torch.equal(original, vectors):
                raise RuntimeError("Warm cache did not reproduce the cold vectors.")
        print("Exact cache replay | bytes:", sum(p.stat().st_size for p in root.rglob("*.bin")))


def main() -> None:
    """Reuse Step 6.2 weights without making any network requests."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--batch-size", type=int, default=4)
    args = parser.parse_args()
    if args.batch_size < 1:
        parser.error("Batch size must be positive.")
    benchmark(JinaEncoder.load(offline=True), args.batch_size)


if __name__ == "__main__":
    main()
