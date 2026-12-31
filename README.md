# FirstMerge

FirstMerge helps contributors find code related to a GitHub issue and prepare a tested pull request locally.

[What's new in v1.2](CHANGELOG.md) covers contribution briefs, issue questions,
manual tracking and usage reporting.

## From issue to contribution

Apply local migrations with `python -m database.migrate`. For a repository
already imported and indexed, run `python -m backend.ingest.history OWNER/REPO`
to add recent closed discussions. Start `python -m uvicorn backend.main:app`
and open [the issue board](http://127.0.0.1:8000/). Choose an issue to review
the patch trail, suggested tests, contribution rules and similar discussions.
Select **Track contribution** to save progress locally. FirstMerge does not
assign issues, post comments or open pull requests.

The local brief works without a Gemini key. For optional explanations, read
[the provider setup](docs/database.md#gemini-provider-check) before enabling a
free-tier key. Google may use public issue text and excerpts to improve its
products. Check the project's AI policy and verify claims against the linked
code. Use [Evaluation](http://127.0.0.1:8000/evaluation#brief-costs) or
`python -m backend.brief.accounting` to inspect list-price estimates.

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

## Reranker fine-tuning

**Live briefs keep hybrid search.** On the same 99 validation issues, hybrid
placed every repair file in the top five for 60 issues. Fine-tuned BGE did
so for 54 and pretrained BGE for 46. Both models reranked the same shortlist
of up to 50 chunks. Candidate Recall@50 stayed at 87.51%.

| Run 8 candidate replay | Acc@5 | Recall@5 | MRR | Median latency |
|---|---:|---:|---:|---:|
| Hybrid | 60.61% | 69.51% | 0.6416 | 39.06 ms |
| Hybrid + pretrained BGE | 46.46% | 55.75% | 0.4749 | 483.23 ms |
| Hybrid + tuned BGE | 54.55% | 65.21% | 0.6005 | 484.94 ms |

Run 8 measured search separately from the retrieval experiment above.
The BGE estimates add fresh reranking time to each saved search time.
The tuned model gained seven issues over hybrid and lost thirteen. Its
paired 95% interval for the Acc@5 change spanned −15.15 to +2.02 percentage
points. These validation results also informed checkpoint selection.

See [local training](docs/training.md#train-and-review-the-full-pilot) and
[paired evaluation](docs/evaluation.md#paired-pilot-checkpoint-comparison)
for the protocol. The Evaluation screen reads local exports. Model weights,
training records and MLflow history stay on the laptop.
