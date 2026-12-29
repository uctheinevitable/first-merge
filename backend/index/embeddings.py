"""Encode issues or Python snippets locally with Jina's nl2code instructions."""

import argparse
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

import torch
from torch import Tensor
from transformers import AutoModel, AutoTokenizer, PreTrainedModel, PreTrainedTokenizerBase


MODEL = "jinaai/jina-code-embeddings-0.5b"
REVISION = "4db235132dafbe56a8b9c5f59b59795ecf58a4a7"
WEIGHTS = Path(__file__).resolve().parents[2] / "weights"
DIMENSION = 896
# Conservative starting budget for the laptop pilot, including the instruction.
MAX_TOKENS = 512
Role = Literal["query", "passage"]
PROMPTS = {
    "query": "Find the most relevant code snippet given the following query:\n",
    "passage": "Candidate code snippet:\n",
}


@dataclass(frozen=True)
class Embedding:
    """Unit-length CPU float32 vector and token counts including the prompt."""

    vector: Tensor
    total_tokens: int
    used_tokens: int


@dataclass
class JinaEncoder:
    """Reuse one local model across requests. Loading is explicit to keep imports offline."""

    tokenizer: PreTrainedTokenizerBase
    model: PreTrainedModel

    @classmethod
    def load(cls, *, offline: bool = False) -> "JinaEncoder":
        """Fetch only the pinned tokenizer and safe weights, or require cached files."""
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        bf16 = device.type == "cuda" and torch.cuda.is_bf16_supported()
        tokenizer = AutoTokenizer.from_pretrained(
            MODEL, revision=REVISION, cache_dir=WEIGHTS, local_files_only=offline,
            trust_remote_code=False,
        )
        model = AutoModel.from_pretrained(
            MODEL, revision=REVISION, cache_dir=WEIGHTS, local_files_only=offline,
            trust_remote_code=False, use_safetensors=True,
            dtype=torch.bfloat16 if bf16 else torch.float32,
        )
        model.to(device)
        model.eval()
        return cls(tokenizer, model)

    def encode(self, text: str, role: Role) -> Embedding:
        """Use the same prompt and pooling rules as a larger batch."""
        return self.encode_batch([text], role)[0]

    @torch.inference_mode()
    def encode_batch(self, texts: list[str], role: Role) -> list[Embedding]:
        """Run one forward pass in input order. Callers bound the batch size."""
        if role not in PROMPTS or any(not text.strip() for text in texts):
            raise ValueError("Expected a nonempty query or passage.")
        if not texts:
            return []
        rows: list[Tensor] = []
        totals: list[int] = []
        for text in texts:
            ids = self.tokenizer(PROMPTS[role] + text, return_tensors="pt")["input_ids"][0]
            totals.append(ids.numel())
            rows.append(ids[:MAX_TOKENS])

        # Right-pad only to this batch's longest prefix. Token zero can occur in
        # real code, so derive both the mask and pooling positions from lengths.
        inputs = torch.nn.utils.rnn.pad_sequence(rows, batch_first=True).to(self.model.device)
        lengths = torch.tensor([row.numel() for row in rows], device=inputs.device)
        mask = torch.arange(inputs.size(1), device=inputs.device) < lengths[:, None]
        output = self.model(input_ids=inputs, attention_mask=mask.long(), use_cache=False)
        indices = torch.arange(len(rows), device=inputs.device)
        last = output.last_hidden_state[indices, lengths - 1].float().cpu()
        norms = torch.linalg.vector_norm(last, dim=1, keepdim=True)
        if last.shape != (len(rows), DIMENSION) or not torch.isfinite(norms).all() or (norms <= 0).any():
            raise ValueError("Invalid Jina embedding shape or norm.")
        return [
            Embedding(vector, total, row.numel())
            for vector, total, row in zip(last / norms, totals, rows, strict=True)
        ]


def sample(encoder: JinaEncoder) -> None:
    """Print a small semantic comparison without using any benchmark issues."""
    print("Sample data |", MODEL, REVISION, encoder.model.device, encoder.model.dtype)
    query = encoder.encode("Remove repeated items while preserving their order", "query")
    print("Query dimensions:", query.vector.numel(), "norm:", query.vector.norm().item())
    print("Query tokens used/total:", query.used_tokens, "/", query.total_tokens)
    for snippet in ("return list(dict.fromkeys(items))", "return sum(prices)"):
        passage = encoder.encode(snippet, "passage")
        similarity = torch.dot(query.vector, passage.vector).item()
        print(f"{snippet} | cosine {similarity:.4f} | tokens used/total "
              f"{passage.used_tokens}/{passage.total_tokens}")


def main() -> None:
    """Run the sample independently of Jupyter, the database and the web app."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--offline", action="store_true", help="Use only cached model files.")
    args = parser.parse_args()
    sample(JinaEncoder.load(offline=args.offline))


if __name__ == "__main__":
    main()
