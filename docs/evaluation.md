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

### Single-repository hybrid pilot

Run `python -m ml.eval.dense_pilot --index 1 --batch-size 4` and then repeat
with `--batch-size 1`. Run one worker at a time. The pilot needs cached dataset
splits, the frozen manifest, the original ZIP and the pinned local Jina weights.
The test split is used only to reproduce overlap exclusions. The pilot saves
one JSON file per invocation under `caches/benchmarks/evaluation/`. Review
`ml/notebooks/10_dense_pilot.ipynb` with the Anaconda base kernel.

Fresh parsing includes PostgreSQL writes and reading the ordered inputs.
Only code is ranked. Vector build time includes the embedding cache and local
Qdrant writes. Search time includes query encoding, BM25, dense ranking, RRF
and citations with both indexes open. Model loading is reported separately.
Step 5 also built a documentation BM25 index, so compare build phases with care.

The scratch schema in firstmerge_test rolls back and temporary indexes are
discarded. Disk figures use file lengths and allocated PostgreSQL table sizes.
Peak allocated CUDA bytes include the loaded model. CPU runs report null.
Use the serial projection for planning only. Compare required space with free
space on both volumes before bulk work. No pilot updates the live board or
the completed validation summaries.

### Resumable dense and hybrid validation

Apply migration 004 with `python -m database.migrate`. Close GPU notebook
kernels and use one evaluation worker at a time. The vector runner uses the
cached split, ZIPs and weights. Keep the BM25 baseline and pilot workers idle.

1. Start one trial with `python -m ml.eval.experiment --start hybrid --limit 1`.
   Use `dense` for a separate cosine-only trial. Each start creates a new run.
2. Check `python -m ml.eval.experiment --status`. A bounded trial stays
   running in PostgreSQL while the CLI exits. The limit counts newly saved
   positions, including exclusions. The full sample size stays fixed.
3. Use `python -m ml.eval.experiment --resume RUN_ID --limit 1`, replacing
   RUN_ID with the printed integer. Omit the limit only for a full continuation.
   The runner checks the sample, query digest, settings and hardware. A completed
   run only regenerates its report. An interrupted search stays pending.

The JSON summary in `caches/benchmarks/evaluation/experiment-RUN_ID.json`
reflects the last successful CLI exit. PostgreSQL holds the durable progress.
Use `--status` after interruption. The runner reuses passage embeddings within
one run under `caches/experiments/RUN_ID/embeddings/`. Qdrant and source tables
are rebuilt in scratch storage per commit. A retry can reuse vectors written
before interruption. Interpret indexing time alongside the encoded count.
Do not compare partial quality summaries to the complete BM25 validation run.

### Paired chunking experiment

Use the existing hybrid AST run or start one with `--start hybrid --chunking ast`.
Run `python -m ml.eval.experiment --start hybrid --chunking fixed --limit 2`
once. Check both IDs with `python -m ml.eval.experiment --status`. Use
`--resume RUN_ID` separately for each unfinished run. Resume reads its saved
chunker version. Keep a single worker active.

Run `python -m ml.eval.chunking --ast AST_ID --fixed FIXED_ID` with the two
numeric IDs. Inspect the newest saved table in `ml/notebooks/11_chunking.ipynb`.
The comparison pairs scored issue IDs and verifies original paths, commits,
hardware and settings. Inspect unmatched IDs before interpreting partial data.
The complete comparison resamples paired issues with replacement 2,000 times
using seed 42. Percentile intervals report fixed minus AST. These intervals
describe the validation subset and do not account for repository clustering.

Fixed windows use the pinned Jina tokenizer, 480 source tokens and 64 tokens
of overlap. Character offsets preserve inclusive line citations even for a
window ending inside a line. Both methods encode path-prefixed passages with
the same 512-token cap. AST indexes definitions, while windows can cover
imports, comments, module statements and decodable files that fail AST parsing.
Check skipped files, truncation and chunk counts alongside quality and cost.

### Paired embedding experiment

New vector trials default to fixed windows and Jina. Keep the completed fixed
hybrid Jina run as the reference (local run 4). Run
`python -m backend.index.embeddings --model bge` once to cache the pinned
[BGE Small weights](https://huggingface.co/BAAI/bge-small-en-v1.5/commit/5c38ec7c405ec4b44b94cc5a9bb96e735b38267a).
Use `python -m ml.eval.experiment --start hybrid --model bge --chunking fixed --limit 2`
once. Resume the printed ID to continue. No model flags are needed for resume.

The pinned Jina tokenizer still creates the 480-token windows with 64-token
overlap. Only BGE weights are loaded for BGE inference. Apply the model card's
query instruction, keep passages unprefixed except for the shared file path,
and normalize the 384-dimensional first-token vector. Preserve the separator
when truncating. Query and passage token counts use each model's own vocabulary.

Use `python -m ml.eval.embedding_comparison --jina 4 --bge BGE_ID` with the
actual run IDs. Review `ml/notebooks/12_embedding_comparison.ipynb`. A partial
report compares only the common scored positions. Full reports use the same
paired bootstrap as the chunking comparison, with BGE minus Jina differences.
The comparator checks per-issue chunk and skipped-file counts. Run 4 did not
store complete chunk inventories, so it cannot verify every source slice by hash.

### Three-way fixed-window comparison

Keep the original AST baseline separate. Start a CPU-only fixed-window trial
with `python -m ml.eval.experiment --start bm25_fixed --limit 2`. Only the cached
Jina tokenizer is needed for window boundaries. Use `--resume RUN_ID` to continue.
After choosing the encoder, start dense retrieval with
`python -m ml.eval.experiment --start dense --model MODEL --chunking fixed --limit 2`
using `jina` or `bge`. Reuse the matching hybrid trial. Run one worker at a time.

Run `python -m ml.eval.retrieval_comparison --bm25 BM25_ID --dense DENSE_ID --hybrid HYBRID_ID`
with the saved numeric IDs. The three methods must match on data, windows,
query digest and host. Dense and hybrid must also agree on model and device.
Inspect the latest report in `ml/notebooks/13_retrieval_comparison.ipynb`.
Every method uses the same scored intersection. Completed runs with matching
coverage and no errors produce three paired comparisons with 2,000 draws each.
Intervals are unadjusted for multiple comparisons and repository clustering.

### Pretrained reranker pilot

Run `python -m backend.retrieve.reranker --download` once to cache the
[pinned BGE reranker](https://huggingface.co/BAAI/bge-reranker-base/commit/2cfc18c9415c912f9d8155881c133215df768a70)
under `weights/`. Repeat with `python -m backend.retrieve.reranker` for offline
inference. Both commands use sample data and leave live briefs unchanged.

Run `python -m pytest tests/test_reranker.py -q` to check batching, tie order,
token accounting, invalid scores and offline loading with test doubles. These
tests do not download weights or exercise the actual model.

For the model check, compare the download-enabled and offline outputs. Record
the revision, device, precision, original input ranks, logits and omitted token
counts. Both runs should return two finite scores in descending order. Inspect
where the duplicate-removal snippet ranks for the sample issue. This example
checks inference only. Retrieval quality requires a paired validation run.

The [model card](https://huggingface.co/BAAI/bge-reranker-base) describes scoring
an issue and a passage together. A larger raw logit ranks earlier for that issue.
Keep retrieval order for ties. The 512-token budget includes separators, so
even a fixed 480-token Jina window can lose code when paired with an issue.
The pilot trims the longer side first and reports omitted tokens separately
using the reranker's tokenizer. Check both counts before interpreting a miss.

### One cached issue before and after BGE

With local Jina and BGE weights ready, stop other vector searches and run
`python -m ml.eval.rerank_issue`. The default uses the smallest indexed demo
with an open issue. To repeat that selection, append the printed snapshot ID
and issue number in that order. Check the commit and avoid syncing issue edits
between comparisons. A keyword fallback stops the pilot.

Read the table in BGE order. Hybrid gives the original position among up to
50 code chunks. Both models see the path and source. Several windows may
share a file. The timer includes pair preparation and scoring after model
loading, including first-call overhead. One issue cannot establish a quality
or latency improvement. Live briefs still use the original ranking.

For an interactive review, run `ml/notebooks/14_rerank_issue.ipynb` in the
Anaconda base kernel. It repeats inference and identifies new top-five chunks.

### Paired reranking pilot on one validation issue

Run `python -m ml.eval.rerank_pilot --index 1` with other evaluation workers
idle. This uses cached splits, the original ZIP, local Jina and BGE weights
and the rollback-only scratch schema in `firstmerge_test`. It rebuilds the
fixed-window hybrid index once. The index is a one-based manifest position.
An excluded position stops the pilot without substituting a different issue.

Compare the first five distinct files before and after ranking the same
up-to-50 code chunks. Candidate Recall@50 must stay unchanged. The combined
latency adds BGE scoring and order reconstruction to resident-index search.
Both timings exclude model loading and indexing. A single observation cannot
estimate typical latency or establish which method performs better.

Open `ml/notebooks/15_rerank_pilot.ipynb` to inspect the latest local JSON
report. Check the printed position, commit and report name before interpreting
the ranks. No completed benchmark run or live brief is updated.

### Resumable pretrained reranking

With other evaluation workers idle, start a new validation subset run using
`python -m ml.eval.experiment --start hybrid_reranked --limit 2`. For the
separate dense candidate experiment use `--start dense_reranked`. Both use
fixed windows, Jina retrieval and the pinned BGE cross-encoder. Both models
stay resident, so check GPU memory during the short run. Model loading and
indexing are excluded from the two latency distributions.

Check `python -m ml.eval.experiment --status` and use the numeric ID printed
by the runner with `python -m ml.eval.experiment --resume RUN_ID`. A limit
counts newly saved positions including exclusions. Resume after interruption
with the same settings and hardware. Starting again creates another run.

Open `ml/notebooks/16_rerank_validation.ipynb` to inspect an exported report.
The report pairs original candidate order (`before_metrics`) with BGE order
(`scored_metrics`) for the same scored issues. Both use the same candidate
Recall@50. Coverage includes exclusions and pending positions. Partial reports
are progress checks only. Per-issue measurement details retain search and
reranking milliseconds and omitted tokens in final rank order. Live briefs
continue to use hybrid retrieval.

### Paired reranker failure analysis

Run `python -m ml.eval.rerank_analysis --run 8` for the completed hybrid
reranking experiment. The audit reads PostgreSQL without running either model.
It verifies the two citation orders, BGE input positions, stored final metrics
and combined times before publishing `rerank-analysis-8.json` locally.
Review `ml/notebooks/17_rerank_analysis.ipynb` with the Anaconda base kernel.

Each scored issue either kept, lost, gained or missed full top-five coverage
in both orders. Gains minus losses give the net change in covered issues.
Individual files can move in opposite directions within one issue. Missing
candidate paths and retrieved paths below rank five can coexist.

Intervals use 2,000 paired issue resamples with seed 42, after minus before.
They describe this validation subset without adjusting for repository clustering
or multiple comparisons. Clue groups overlap. Token omissions and skipped
files identify cases to inspect. They cannot establish a cause. In particular,
the embedding truncation count does not measure BGE pair truncation.

### Paired pilot checkpoint comparison

After a completed or early-stopped pilot, run `python -m ml.eval.pilot_comparison`
with PostgreSQL available and no other GPU workers. Both BGE passes use the
same pinned tokenizer, FP32 parameters, pilot autocast setting and batches of
four on the original Run 8 hybrid candidates. The historical pretrained
measurement used a different inference precision policy. Use the fresh
pretrained pass for the paired comparison.

Warm up each pass once. Combine the saved search milliseconds with new
reranking milliseconds per issue before calculating p50 and p95. These
estimates exclude loading, indexing and candidate recovery. Evaluation runs
pretrained first, so thermal effects may influence timings.

The CLI checks the selected validation MRR before replacing the local
`caches/benchmarks/evaluation/pilot-comparison.json` report. Open notebook
34 after a successful run. The 2,000 paired bootstrap draws use seed 42.
Read each difference as the first named method minus the second. The same
validation sample selected the checkpoint, so the intervals are exploratory.
Failure flags overlap and count only issues where tuned BGE missed full
top-five coverage. An absence of code clues does not establish issue quality.

### Traceback promotion on the original hybrid order

Run `python -m ml.eval.traceback_boost --run 8` with the frozen splits cached.
Review `ml/notebooks/18_traceback_boost.ipynb` using the Anaconda base kernel.
The replay verifies the manifest and query digest, then uses saved hybrid
candidates. It requires no model inference. No live ranking changes are made.

Prioritize windows containing a Python traceback line, then other windows
from uniquely matched files. Preserve hybrid order within each group. A
filename may be unique within the shortlist and ambiguous in the full project.
Line numbers may refer to another version. Function names are not scored.

Compare Acc@5 on all paired issues first. Inspect Recall@5, MRR, gains and
losses and the original traceback clue group before considering adoption.
Intervals are paired, boosted minus hybrid. Latency adds separately measured
CPU work to saved search times and is only an estimate. Candidate Recall@50
must remain unchanged.

### Low-confidence threshold selection

Run `python -m ml.eval.confidence --run 8` and review
`ml/notebooks/19_confidence.ipynb` with the Anaconda base kernel.
Use the original hybrid candidates. The top chunk identifies the first file.
A first-file hit means the historical patch changed that file. This proxy can
miss useful context in other files. Acc@5 still requires all target files.

Compare no warnings with five raw RRF cutoffs equal to the scores for two
retrievers placing the same chunk at ranks 50, 20, 10, 5 or 2 respectively.
Warn strictly below the cutoff. Coverage is the share of scored issues left
unwarned. Report both groups, including correct starts that would be flagged.
Maximize the mean of the fraction of correct starts retained and the fraction
of misses flagged. Prefer fewer warnings on ties. Keep the baseline if either
class is absent. Revalidate after changing the retrieval model or ranking.
These are selection results on validation data, not independent estimates.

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

### v1.0 validation results

Live briefs use hybrid search with Jina Code, fixed 480-token windows and
64-token overlap. Run 8 saved all 100 frozen SWE-bench validation positions.
One issue had no eligible target, leaving 99 paired issues and zero errors.
Six repairs involved more than five eligible files. These are file-level
validation results. Loc-Bench remains reserved for independent reporting.

| Ranking | Acc@5 | Recall@5 | MRR | Candidate Recall@50 | p50 | p95 |
|---|---:|---:|---:|---:|---:|---:|
| Hybrid | 60.61% | 69.51% | 0.6416 | 87.51% | 39.06 ms | 75.17 ms |
| Hybrid + pretrained BGE | 44.44% | 54.23% | 0.4720 | 87.51% | 428.97 ms | 770.05 ms |
| Hybrid + traceback promotion | 61.62% | 70.96% | 0.6120 | 87.51% | ~39.07 ms | ~75.33 ms |

Each alternative reordered the original hybrid shortlist independently.
Times exclude indexing and model loading. Traceback timings estimate the
combined cost using a separate CPU replay. The replay used Python frame
paths and lines. It did not match function names independently.

BGE lost full coverage on 20 issues and gained it on four. The paired 95%
interval for the Acc@5 change was −25.25 to −7.07 percentage points.
Traceback promotion gained one issue and lost none, with an interval of
0 to +3.03 points and a lower MRR. Neither changes live order.

At least one target was missing from the shortlist on 19 issues. BGE placed
a retrieved target below fifth on 44. These groups overlap. Truncation,
skipped files and missing text clues are observations, not established causes.

The live warning uses the leading hybrid score strictly below 2/70.
The first file was a repair target for 43 of 73 unwarned issues and 9 of
26 warned issues. The warning caught 17 of 47 incorrect starts. All files
remain visible. This same subset was used to select the cutoff.

### Evaluation screen

The **Fine-tuning results** card compares the three Run 8 candidate orders.
It reads the paired pilot export, the validation manifest and the pilot
progress report. It checks split and issue identities, candidate permutations,
file scores, aggregate metrics and coverage transitions without opening model
weights. If these files are missing or inconsistent, earlier tables remain
available. Check the saved pilot before regenerating the comparison.

For the selected update 260, tuned BGE improved Recall@5 over the matched
pretrained replay by 9.46 percentage points (paired 95% interval +1.17 to
+17.51) and MRR by 0.1256 (+0.0560 to +0.1947). The Acc@5 change was +8.08
points (−1.01 to +17.17). Against hybrid, the intervals for all three
quality differences included zero. The estimated median latency increase
was 445.88 ms (+438.05 to +462.51 ms).

Of the 45 tuned misses, 19 lacked a target in the shortlist, 34 had a
target below fifth place and eight had both problems. Six repairs required
more than five files. The earlier **Ranking and confidence** card retains
its original BGE scores and timings from Step 7. It used a different
precision policy. Use the matched replay for the effect of training.

Check the expanded intervals and stacked method labels at 360 px in both
themes. Switching the BM25 issue filter must leave all 99 paired issues
in the comparison.

The retrieval, chunking and embedding tables read local JSON exports from
`caches/benchmarks/evaluation/`. The latest complete Jina retrieval comparison
matching the baseline manifest anchors the other two tables. They must share
the hybrid run, its measurements and the paired issue IDs. A partial export
cannot replace a complete one. If tables are missing, check the run IDs and
repeat the comparison commands above using the same fixed-window Jina hybrid run.

Expand the Acc@5 differences to check the direction and interval in percentage
points. Index time is in minutes and peak GPU allocation is in MiB. The issue
filters below the tables apply only to the original BM25 baseline. Check all
three tables in both themes at 360 px, including the run labels on stacked rows.

The Ranking and confidence section uses the highest matching run ID with
complete reranking, traceback and warning exports. The reports must share
the baseline manifest, the excluded issues and the same hybrid candidates'
coverage. The two ranking reports must cover the same issue IDs. If missing,
regenerate the exports for the completed hybrid reranking run, for example
`python -m ml.eval.rerank_analysis --run 8`,
`python -m ml.eval.traceback_boost --run 8` and
`python -m ml.eval.confidence --run 8`.

Compare the hybrid and BGE timings with Run 8 itself. The earlier retrieval
comparison used different timed searches. Traceback latency includes a separate
CPU replay. Expand the gains and losses and check that switching the baseline
issue filter leaves the paired counts unchanged. At 360 px verify the method
and warning labels in both themes, including the expanded interval text.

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
