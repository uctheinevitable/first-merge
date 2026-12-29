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
can cause false matches. Exclude all repositories shared with Loc-Bench.

### Fixed validation subset

Run `python -m ml.data.split` twice and compare the printed SHA-256 values.
Review `ml/notebooks/02_validation_split.ipynb` in the base kernel.
The ignored `caches/datasets/split-v1.json` stores the pinned sources, seed,
original IDs, repositories and base commits. A changed split cannot overwrite it.

Seed 42 orders repositories and instances by SHA-256. Take four repositories
with at least 25 candidates each, then 25 instances per repository. Exclude
their remaining instances from training. Report the result as a balanced
validation subset. Record later snapshot and patch exclusions without silently
replacing selected issues. The training pool is provisional.

### Historical targets

Run `python -m ml.data.history` to inspect all frozen patches locally after
Step 5.3. Use `--first` for one GitHub snapshot or `--index 12` to inspect
position 12 in the original one-based order. The notebook
`ml/notebooks/03_historical_targets.ipynb` summarizes coverage by repository.
The CLI checks old text and context against UTF-8 bytes with normalized line
endings. An insertion without context only allows a position check.

Report existing Python paths from the repair patch. Track new files and other
languages separately. Keep unsupported patches visible and preserve every
frozen position. Do not feed patch text, paths or hints into retrieval.
When documenting evaluation code, explain coordinate systems, exclusions
and leakage risks in plain language beside the logic they affect.

### Single-issue pilot

From the project root run `python -m ml.eval.pilot --index 1` with migration
003 applied. Review `ml/notebooks/05_bm25_pilot.ipynb`. Each invocation records
a separate one-issue validation subset in the main database. The manifest
hash identifies the parent sample. The settings include the frozen position.
Use only the historical problem statement as the query.

Index time covers fresh parsing, PostgreSQL indexing and both BM25 builds.
Search time covers tokenization, ranking up to 50 positive code chunks and
loading citations. Download, verification and result storage are separate.
Treat the size and time extrapolations as planning estimates. The temporary
index is discarded per snapshot. ZIPs remain cached. Check the PostgreSQL
volume separately if it differs from the workspace drive.

### BM25 validation baseline

Run `python -m ml.eval.baseline` only to start a new experiment. Run one worker
at a time because the scratch schema is shared. Each outcome commits separately.

- Check `python -m ml.eval.baseline --status` at any time. It only reads local
  checkpoints and reports whether the API client has a token configured.
  Token validity and permissions cannot be verified offline.
- After a rate-limit pause, wait until the printed local retry time. Use
  `python -m ml.eval.baseline --resume` to continue one compatible unfinished run.
  A progress counter such as [59/100] identifies a sample position.
- When several runs match, use the explicit command printed by status for
  the intended run. Resuming a completed ID only rebuilds the report.
  Neither resume mode creates a new experiment.

Review `ml/notebooks/06_bm25_baseline.ipynb` and the local report in
`caches/benchmarks/evaluation/`. Check pending, excluded and error counts before
using any scores. Resume skips all committed outcomes, including errors.
Review persistent failures before starting another trial. Keep the 100 frozen
positions and evaluate the pilot issue again alongside the others.

Group scored issues by repository and by issue-text clues. The rules detect
Python filenames, traceback markers and likely calls, definitions or class
names. These are approximate, overlapping groups. No clue means no rule matched.

### Evaluation screen

Open `/evaluation` to see the latest completed BM25 validation run. The page
uses the same summary calculation as the notebook. It reads stored predictions
and never starts a new evaluation. The optional audit comes from
`caches/datasets/audit.json` when the source revisions match.

Check the run ID, counts and rounded values against the CLI report. Select
a retrieval outcome, open an issue and compare its expected paths with the
first five distinct files in the final ranking. Check pagination and Back.
Repeat in both themes at 360 px, including long paths, visible keyboard focus,
readable metric labels and no sideways scrolling.

### Reproducibility checks

Use `python -m ml.eval.verify --run 2` for local run 2, substituting the ID
of a completed BM25 validation run on another installation. This checks both
cached Parquet files, regenerates the seeded manifest in memory, compares the
run configuration and patch targets, and recomputes hit counts and first ranks
from stored predictions. The exported JSON must match the database report.
This checks saved evidence only.

Add `--replay` to rebuild each scored snapshot using the cached ZIPs. Run one
worker at a time. No GitHub requests or new evaluation runs are made. A missing
or ambiguous ZIP stops the check. The scratch schema in firstmerge_test is rolled
back after each issue. Chunk IDs, ranks, paths and line ranges must match exactly.
BM25 scores use relative tolerance 1e-6 and absolute tolerance 1e-9. Fresh timings
vary with machine load and are excluded from the comparison. Use the original
hardware and software configuration for this local regression check.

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

Use `ml/eval/metrics.py` and review the worked example in
`ml/notebooks/04_retrieval_metrics.ipynb`. These are FirstMerge definitions.

- Supply chunk paths in descending score order with deterministic ties. The
  first occurrence of each path gives its file rank. Keep the original
  pre-reranking candidate list separate from the final ranking.
- Acc@5 requires every distinct eligible path in the first five files. Keep
  issues with more than five paths and report their count. Recall@5 is the
  fraction found per issue. Average issues equally.
- MRR uses the first relevant file anywhere in the supplied ranking. A miss
  contributes zero. Record the retrieval depth with benchmark results.
- For candidate Recall@50, truncate to 50 chunks before deduplicating paths.
- Count issues without targets separately. Empty search results score zero
  for eligible issues. Track patch, snapshot and retrieval errors separately.
- Measure retrieval latency in milliseconds for scored issues. Use inclusive
  linear interpolation for p50 and p95. Empty groups have undefined metrics.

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
