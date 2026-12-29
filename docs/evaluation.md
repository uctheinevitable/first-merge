## Data and evaluation

- **Test set:** `czlll/Loc-Bench_V1`, split `test`. Reporting only, never training or tuning.
- **Training data:** the `train` split of `princeton-nlp/SWE-bench`. Use the issue text only, never `hints_text`.
- **Feasibility audit first (step 5):** total issues, unique repositories, shared repositories, shared issues, eligible issues left and issues per repository.
- **Leakage:** always remove shared issues. Decide on removing shared repositories from the audit and record why. Split training and validation by repository.
- **Size:** 500 issues to prove the pipeline, then up to 3,000 if the audit and timing allow.
- **Validation sample:** 100 fixed SWE-bench issues, built in step 5, not in Loc-Bench and excluded from training. Use it for all choices.

### Exploratory notebooks

Run `python -m ml.data.audit` from the project root or open
`ml/notebooks/01_dataset_audit.ipynb` with the Anaconda base kernel.
Both use the same Python functions. Restart and run all cells before interpreting
results. Clear outputs before committing. Use validation data for debugging rankings.

Audit counts refer to benchmark instances. Within a repository, flag an ID match
or identical issue text after whitespace normalization. These are possible shared
issues. Reworded issues with different IDs can escape detection, and templates
can cause false matches. Compare the remaining pool with and without shared
repositories before selecting a policy. Patch eligibility is checked separately.

**Patch to chunk** (read files at `base_commit`, use old-side lines):

- Changes to imports, globals or top-level code map to module-level chunks. Deleted functions map using the old snapshot; renames use the original path.
- A new function maps to its enclosing scope only when justified. New files are excluded as retrieval targets.
- Several changed functions mean several positives. Use one consistent rule for nested functions.
- Report how many issues are excluded, and why.

**Negatives:** 7 high-ranked BM25 chunks from files the patch did **not** modify. Unchanged code can still be relevant; document this limit. The model predicts likely edit locations.

**Chunks to files:** a file's score is its best chunk's score. Deduplicate, then take the top 5 files.

**Time rules**

- Benchmark: the dataset's `base_commit` and its issue text.
- Similar-issue search on past data: exclude later discussion, later issues and the fixing PR.
- Live app: the indexed commit and current public information.

**Metrics**

- File-level Acc@5 (all changed files in the top 5), Recall@5, MRR, p50 and p95 latency; then function level. Check definitions against LocAgent's code before comparing.
- Candidate Recall@50: how many changed files the top 50 chunks cover before reranking.
- Paired bootstrap 95% confidence intervals when comparing methods on the same issues.
- Separate results, with counts, for issues with a file path, a traceback, a function or class name, or no location clue (groups may overlap).
- Label any subset result as a subset.

**Failure analysis:** missing from candidates, ranked too low, vague issue, parsing failure, code truncated by the reranker, fix needs a new file.

**Traceback boosting:** try boosting files and functions named in the issue. Keep it only if validation improves.

**Low confidence:** never show raw scores as percentages. Pick a threshold on validation (again after changing models), report coverage against accuracy, and say: "These files may be relevant, but the evidence is too weak to name a reliable starting point."

**Reproducibility:** save dataset version, repository commit, model revisions, chunking and retrieval settings, seed, checkpoint and hardware with every result.

Related work to cite in the README: LocAgent and SweRank.

### Two comparison experiments (step 6)

1. **Chunking:** fixed-size (with overlap) vs AST chunks, using the same retriever and a similar token size.
2. **Embeddings:** `jinaai/jina-code-embeddings-0.5b` vs a small general model, `BAAI/bge-small-en-v1.5`, on the same chunks.

Compare file-level Acc@5, Recall@5, MRR, latency, indexing time and peak VRAM. Choose winners on a fixed 100-issue validation sample from SWE-bench train (nothing shared with Loc-Bench, and excluded from later training). Then report on Loc-Bench. Record the results in `DECISIONS.md`, even if the simpler option wins.
