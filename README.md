# FirstMerge

FirstMerge helps contributors find code related to a GitHub issue and prepare a tested pull request locally.

## Issue search

Live briefs combine BM25 keyword matches and Jina semantic matches with
reciprocal rank fusion. Python code uses 480-token windows with 64 tokens of
overlap. The brief shows up to five distinct code files with commit-pinned
line references. Documentation has its own keyword ranking. If semantic
search is unavailable, the brief explains the fallback to BM25.

See [live indexing and cached snapshots](docs/database.md#live-contribution-briefs)
for the indexing commands.

## Local code embeddings

Hybrid search uses [Jina AI's Jina Code Embeddings 0.5B](https://huggingface.co/jinaai/jina-code-embeddings-0.5b).
The model weights are licensed under [CC BY-NC 4.0](https://creativecommons.org/licenses/by-nc/4.0/) for non-commercial use.
The first run of `python -m backend.index.embeddings` downloads the pinned model to the ignored `weights/` directory.
Use `python -m backend.index.embeddings --offline` to repeat the sample from that cache.

## Validation results

The frozen SWE-bench training subset contained 100 issues across four
repositories. One issue had no eligible target. All three methods used the
same fixed windows and the same 99 scored issues.

| Retrieval | Acc@5 | Recall@5 | Candidate Recall@50 | Median search |
|---|---:|---:|---:|---:|
| BM25 | 34.34% | 39.83% | 75.59% | 6.28 ms |
| Jina dense | 55.56% | 65.42% | 90.02% | 56.54 ms |
| Hybrid | 60.61% | 69.51% | 87.51% | 76.53 ms |

Hybrid found every target file in the first five files for 60 of 99 issues.
Its Acc@5 lead over dense was uncertain. The paired 95% interval ranged
from −2.02 to +12.12 percentage points. Timings exclude index construction.
See [evaluation](docs/evaluation.md) for the protocol and saved comparisons.

## Experimental reranking

The [BGE reranker pilot](docs/evaluation.md#pretrained-reranker-pilot) scores
issue and code pairs locally using sample data. Live briefs and the validation
results above still use the original retrieval rankings.
