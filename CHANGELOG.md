# FirstMerge changelog

## v1.2 · Contribution briefs and tracking

- Review commit-pinned evidence, suggested tests, reporter instructions,
  contribution policies and a draft comment. All GitHub activity is read-only.
- Import recent closed discussions. Verified fixes require a matching
  closing commit and merged PR in the same repository.
- Request optional Gemini explanations and ask issue-specific questions.
  Questions select evidence locally. Broad reproduction and test questions
  use direct local evidence when available. Source links still require review.
- Save manual progress and stage history in PostgreSQL. Removing the local
  repository index preserves tracking records.
- Inspect generation latency, estimated list-price cost and measurement
  coverage in Evaluation. The totals include retries and separate Q&A calls.

Upgrading from v1.1 requires migrations 005–007. Run
`python -m database.migrate` before starting the app. No reindex is required
when the original pinned ZIP is available. Gemini is optional.

## v1.1 · Reranker training and evaluation

**Live briefs keep hybrid search.** The Evaluation screen now compares
hybrid search, pretrained BGE and fine-tuned BGE on the same candidate
lists. Expand the comparison to see which methods gained or lost full
top-five coverage and how much uncertainty remains.

### Training

- Mapped historical Python repairs to pre-fix code windows. The pilot
  retained 2,076 groups from 388 positions after exclusions and deduplication.
  Each group pairs one positive with seven BM25 competitors.
- Added overlap checks, issue weighting, a memory-mapped token cache and a
  CUDA memory probe. Training supports checkpoint recovery and local MLflow
  tracking.
- Selected update 260 by validation MRR. Training stopped after update 520
  when MRR fell from 0.6005 to 0.5650. Peak reserved training memory was
  4.209 GB on an RTX 4050 Laptop GPU.

### Validation

Of 100 frozen SWE-bench training issues, 99 had eligible repair files.
All three methods used the same 4,942 candidate slots across those issues.

| Method | All repair files in top five | Recall@5 | MRR | Median latency |
|---|---:|---:|---:|---:|
| Hybrid | 60/99 | 69.51% | 0.6416 | 39.06 ms |
| Pretrained BGE | 46/99 | 55.75% | 0.4749 | 483.23 ms |
| Fine-tuned BGE | 54/99 | 65.21% | 0.6005 | 484.94 ms |

Fine-tuned BGE gained seven issues over hybrid and lost thirteen. The
paired 95% interval for the Acc@5 difference included zero. The extra
latency had no demonstrated quality benefit over hybrid on this sample.
BGE latency estimates add measured reranking time to saved search time.
These issues also guided checkpoint selection. Independent evaluation
remains pending.

See [training and recovery](docs/training.md#train-and-review-the-full-pilot)
and [paired evaluation](docs/evaluation.md#paired-pilot-checkpoint-comparison).
Training data, model weights, reports and MLflow history stay local.
