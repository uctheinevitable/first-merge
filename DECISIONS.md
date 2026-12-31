# FirstMerge decisions

## Step 2.1 — GitHub identity and cache freshness

Use GitHub IDs for relationships and enforce issue and PR numbers per repository.
Store labels and assignee logins as text arrays because the board only needs membership checks.
Track complete issue refreshes separately from PR-link checks. The no-open-PR filter
requires a current, complete link check and no linked open PR. Invalidate the check
when refreshing issue data without refreshing its links.

## Step 2.3 — Open issue cache

Reuse complete snapshots for 15 minutes, including repositories with zero open issues.
Buffer one repository in memory to avoid holding a write transaction during GitHub retries.
After a complete download, mark missing issues closed locally and publish the new
snapshot in one transaction. This infers board membership, not a GitHub closure time.

## Step 2.4 — Repository progress

The single-process local server runs one import at a time with FastAPI background
tasks. HTMX polls an in-memory job ID. Restarting loses live status, while completed
imports remain in PostgreSQL. Block local deletion during an import.

## Step 2.5 — Issue board and PR evidence

The board reads PostgreSQL only. Real issues open on GitHub until briefs are available.
During import, GitHub Search `-linked:pr` provides evidence of no closing reference
for matching issue IDs and update times. This can exclude issues with closed links.
Only fresh matches without a known open PR pass the filter. Missing, stale or
incomplete evidence stays unverified. Search failure does not block issue import.

## Step 3.1 — Chunk identity across commits

Use (file_id, chunk_id) as the primary key for code and documentation.
The UUIDv5 can recur when a chunk is unchanged across commits. Each snapshot
owns its file rows, so deleting one snapshot preserves the others. This repeats
some text in PostgreSQL but keeps snapshot cleanup simple. Use SHA-256 for content.

## Step 3.2 — Local snapshots

Cache GitHub ZIPs by numeric repository ID and full commit SHA. Read selected
files directly to preserve original bytes and avoid extracting untrusted paths.
Check public visibility and HEAD on each fetch. Only the API receives a token.
Reject archives above 64 MiB or selected sources above 2 MiB per file or
256 MiB combined to bound local resource use.

## Step 3.3 — Python definition boundaries

Keep whole classes and functions as well as their nested definitions. The overlap
preserves context and lets a method have its own citation. Use dotted names,
include decorators and retain original line endings. Files without definitions
yield no chunks. Report decoding and syntax failures separately from empty files.

## Step 3.4 — Documentation sections

Each heading starts a section that ends before the next heading at any level.
Keep nonblank introductory text with a null heading and retain heading markup
in the content. Scan common Markdown and reStructuredText syntax without
rendering directives or following includes. This keeps sections disjoint but
does not reproduce every renderer's interpretation of complex markup.

## Step 3.5 — Parse reuse and stable IDs

Cache parsed text and boundaries by raw file SHA-256 and format-specific
chunker version. Bump that version when parsing or serialization changes.
Reattach the current path and commit on every lookup. Store checksummed JSON
under caches/chunks and replace entries only after a complete write.

Use UUIDv5 with namespace uuid5(NAMESPACE_URL, "urn:firstmerge:chunk:v1").
The name is a compact ASCII-escaped JSON array of numeric GitHub repository ID,
path, symbol or nullable heading, inclusive start and end lines, and SHA-256 of
UTF-8 chunk text. Excluding the commit keeps unchanged citations stable.

## Step 3.6 — Snapshot transactions

Download before opening the database transaction. Serialize writers on the
snapshot row and stream one file at a time. Reuse rows with matching file hash
and chunker version. Replace changed chunks and remove obsolete or unparseable
paths only within that snapshot. Report skipped sources separately.
Archive and database failures roll back the whole transaction. Local parse
caches remain reusable. Indexing leaves the issue sync timestamp untouched.

## Step 3.7 — Single-repository benchmark

Use one pinned archive, a new chunk cache and a rollback-only schema in
firstmerge_test. Time index_snapshot twice with a monotonic clock. The repeat
reuses both cache and database rows. Neither run includes network, migrations,
durable commit or verification. A fresh cache can still reuse identical files
within that run. OS caches are uncontrolled.

Report ZIP and cache file lengths plus allocated PostgreSQL table, index and
TOAST bytes for the five repository/index tables. This estimate excludes WAL,
sequences and temporary overhead. Check workspace free space separately.
Compare SQL counts after each pass, then verify stored text and hashes against
the cited lines. Keep machine-specific JSON reports in ignored caches/benchmarks.

## Step 5.1 — Benchmark inputs

Pin each public Parquet split by Hugging Face commit, byte count and SHA-256.
Use DuckDB in memory to inspect local files without a dataset loader or extra
database service. PostgreSQL remains the store for evaluation results.
Preview identifiers only. A dataset revision change requires reviewing the pins.

## Step 5.2 — Exploration and overlap

Keep reusable calculations in tested Python modules. Numbered notebooks import
them for interactive debugging so execution order cannot change the CLI logic.
SWE-bench IDs can refer to PRs. Conservatively exclude same-repository matches
on either instance ID or whitespace-normalized issue text. Count their union
once. The audit found 14 ID matches including all 11 text matches.

For Step 5.3, exclude all 11 Loc-Bench repositories shared with SWE-bench
from both training and validation. Keep Loc-Bench intact for reporting.
This reduces the candidate pool from 18,994 after instance filtering to
7,145 across 24 repositories. The smaller pool still allows planning for
the 500-instance pilot while testing transfer to unseen repositories.
Reserve whole validation repositories and recheck capacity after snapshot
and patch checks before scaling toward 3,000 training instances.

## Step 5.3 — Fixed validation subset

Use seed 42 and stable hash ordering over repository names, then instance IDs
within each selected repository. Four projects contribute 25 instances each.
Equal quotas limit dominance by large repositories but leave small repositories
with fewer than 25 candidates out of validation. Reserve all four projects
from training. Keep the manifest local and reproducible from pinned inputs.

## Step 5.4 — Historical file targets

Use the original path in the repair diff and the exact GitHub base commit.
Limit this baseline to existing Python files. Record other files separately
and reject unsupported patches as a whole to avoid incomplete labels.
Keep insertions as boundaries until Step 8 can determine enclosing scopes.
Use the existing ZIP reader and limits. Never apply the patch.

## Step 5.5 — File-level scoring

Weight each eligible issue equally. Count all targets for strict Acc@5 even
when more than five files changed. Report this limitation alongside recall.
Keep empty rankings as misses and no-target issues as explicit exclusions.
Use the full supplied file ranking for MRR and only the original first 50
chunks for candidate recall. Use inclusive percentiles for small samples.

## Step 5.6 — Evaluation history

Use relational columns for run identity, outcomes and raw metric counts.
Use JSONB for method-specific settings and hardware. Store chunk ranks and
citations for candidate and final stages independently of the live index.
This duplicates some metadata but keeps old runs inspectable after cleanup.
Save each issue and both rankings atomically. Failed requests and no-target
exclusions have no scores. A measured miss contributes zero hits.

## Step 5.7 — One-issue BM25 pilot

Use a fresh rollback-only schema in firstmerge_test and a temporary file cache.
Persist only completed pilot evidence in firstmerge. Restrict retrieval to
code and use the existing score and UUID ordering at depth 50 for both stages.
Keep pilot runs separate from full validation summaries. Use the first frozen
position for repeatability, regardless of whether its target ranks highly.

## Step 5.8 — Resumable validation baseline

Repeat the pilot search protocol in frozen order and commit each outcome
independently. Rebuild summaries from stored counts so interrupted runs retain
their earlier measurements. Require matching manifest, settings and hardware
on resume. Keep missing targets and processing errors separate from misses.
Use issue-text heuristics for overlapping diagnostic groups only.

## Step 5.8.1 — Checkpoint recovery

Resume automatically only when one unfinished run matches the original
configuration. Recover by committed instance ID, including excluded issues.
Keep the experiment fingerprint unchanged because the warning filter and
diagnostic output do not affect ranking. Token status reports presence only.

## Step 5.9 — Evaluation screen

Show the most recently completed BM25 validation run. A pilot or a partial
run cannot replace it. Reuse the notebook report calculation against PostgreSQL.
Derive file order from each path's earliest final chunk. Treat audit JSON as
optional so a missing local cache cannot hide the saved experiment.

## Step 6.2 — Local embedding pilot

Use Transformers directly with Jina's nl2code prompts and last-token pooling.
Start with one unpadded input and a 512-token limit including the instruction
to bound GPU memory on the 6 GiB laptop. This can drop late clues. Report
original and used lengths and revisit the limit before bulk evaluation.
Keep normalized float32 vectors on CPU so comparisons do not retain GPU state.

## Step 6.3 — Embedding reuse

Cache the entire input with its role, prompt, model revision, precision, token
limit and vector format. Identical text can share a vector across snapshots.
Keep citations separate. Batch size affects rounding, so record it for timing
and use fresh cache directories for controlled batch comparisons. Start at four
inputs per forward pass until the repository pilot measures memory use.

## Step 6.4 — Local dense code retrieval

Use one local Qdrant folder per code index fingerprint. This costs extra disk
across snapshots but prevents shared chunk IDs from overwriting membership.
Use the same path and content as BM25. Store only UUIDs and vectors in Qdrant,
then resolve citations against the selected PostgreSQL snapshot. Break cosine
ties by UUID, extending the search when a tie crosses the requested cutoff.

## Step 6.5 — Reciprocal Rank Fusion

Start with equal weights and k = 60. BM25 and cosine scores have different
scales, so use one-based ranks and discard score gaps. Retrieve up to 50 code
chunks per method from the same snapshot rows. Keep the best 50 fused UUIDs
with UUID tie-breaking before file deduplication. These settings are provisional
until the validation comparison. The display limit only affects printed rows.

## Step 6.6 — Historical hybrid pilot

Use the first frozen position and fresh temporary indexes per batch size.
Measure actual local Qdrant build cost before projecting a bulk run. Keep pilot
evidence in separate JSON files so timing trials cannot replace a validation
summary. The cost estimate assumes serial cold builds with no cross-issue reuse.

## Step 6.7 — Resumable vector experiments

Start with batch 4. On frozen position 1 it indexed in 157.36 s versus 181.49 s
for batch 1, with the same first five files and about 54 MiB more peak VRAM.
Keep the 512-token limit for now and record truncation per issue. Reuse passage
embeddings within one run, isolate new runs, and rebuild Qdrant per snapshot.
Commit measurements and rankings together. Require explicit run IDs to resume
so a changed configuration cannot silently start another long experiment.

## Step 6.8 — Chunking comparison protocol

Keep the AST hybrid configuration and vary only Python chunking. Use 480 Jina
source tokens with 64 tokens of overlap, leaving nominal space for the prompt
and path. Compare paired issue outcomes and report the change in coverage,
including module-level text. Retain AST for live indexing pending full results.

## Step 6.8 — Select fixed windows for retrieval

Keep 480 Jina tokens with 64-token overlap for subsequent retrieval experiments.
On 99 paired SWE-bench validation issues (one exclusion, zero errors), hybrid
run 4 covered every target in the top five for 60 issues versus 48 for AST
run 3. Acc@5 rose 12.12 percentage points (paired 95% interval +4.04 to +21.21).
Recall@5 rose from 57.15% to 69.51%, MRR from 0.5658 to 0.6416, and candidate
Recall@50 from 76.96% to 87.51%. All four paired quality intervals exclude zero.

Indexing fell from 57.63 to 45.62 minutes and p95 from 330.76 to 104.99 ms.
Median latency rose from 71.07 to 76.53 ms. Peak allocated VRAM was 1,025.33
versus 1,020.33 MiB. Fixed windows skipped 4 file occurrences versus 129 and
truncated 0 passages versus 29,884. Coverage also changed, so the results cannot
isolate the effect of overlap alone. Keep AST available for symbol boundaries.
Live brief integration remains scheduled for Step 6.11.

## Step 6.9 — Hold window boundaries constant

Reuse run 4 as the Jina reference. BGE uses the same Jina boundary tokenizer
and its own tokenizer for encoding. Isolate vector stores and cache records
by model, revision, dimension and pooling recipe. Decide on the encoder after
the complete paired comparison.

## Step 6.9 — Keep Jina Code 0.5B for retrieval

On 99 paired validation issues, Jina (run 4) ranked the first relevant file
earlier on average than BGE Small (run 5). MRR was 0.6416 versus 0.4902.
The paired 95% interval for Jina minus BGE was +0.0950 to +0.2143. Acc@5
was 60.61% versus 54.55%, Recall@5 69.51% versus 64.36%, and candidate
Recall@50 87.51% versus 85.30%. Those three difference intervals include zero.

Prioritize early useful citations over BGE's lower costs. Jina used 1,020.33
versus 83.34 MiB peak allocated VRAM, 45.62 versus 27.37 minutes indexing,
and 76.53/104.99 versus 31.09/62.80 ms p50/p95. Jina truncated no passages
and BGE truncated 88,985 of 117,320. The selected windows use Jina tokenization,
so this decision applies to this pipeline. Jina weights are non-commercial.

## Step 6.10 — Match retrieval inputs

Run BM25 again on the selected fixed windows under method bm25_fixed. Keep
the original BM25 run as the historical AST baseline. Use the same paired
issues for all three methods and require the same encoder for dense and hybrid.
The fixed keyword run uses the CPU tokenizer without loading neural weights.

## Step 6.10 — Use hybrid retrieval for the five-file brief

On 99 paired validation issues, fixed-window BM25 (run 6), Jina dense (run 7)
and hybrid RRF (run 4) covered every target in 34, 55 and 60 top-five lists.
Recall@5 was 39.83%, 65.42% and 69.51%. Choose hybrid for its observed file
coverage. Its Acc@5 advantage over dense was 5.05 percentage points with a
paired 95% interval of -2.02 to +12.12 points. All four hybrid versus dense
quality intervals included zero. Median retrieval rose from 56.54 to 76.53 ms.
These are resident-index measurements on the frozen validation subset.

Keep BM25 as the offline fallback. Revisit dense candidates in Step 7 because
their Recall@50 was 90.02% versus 87.51% for hybrid. Dense also had slightly
higher MRR (0.6547 versus 0.6416). Reranking cannot restore omitted candidates.

## Step 7.1 — Evaluate the cross-encoder separately from live search

Use [BAAI/bge-reranker-base](https://huggingface.co/BAAI/bge-reranker-base/commit/2cfc18c9415c912f9d8155881c133215df768a70)
to score each issue and code passage together. This adds a model evaluation
per pair, so the pilot batches four pairs at a time. Sort by descending raw
logit and preserve retrieval order for ties. Logits express relative relevance
within an issue and have no calibrated probability interpretation.

Share 512 tokens between the two inputs and special tokens. Trim the longer
input first and count omissions on each side so failure analysis can distinguish
missing issue context from missing code. Keep hybrid retrieval unchanged while
we measure the effect of reranking on quality and latency.

## Step 7.5 — Retain hybrid order for live briefs

On Run 8's 99 scored validation issues, pretrained BGE reduced full top-five
coverage from 60 to 44 issues and Recall@5 from 69.51% to 54.23%. MRR fell
from 0.6416 to 0.4720. Median search time rose from 39.06 to 428.97 ms.
Both orders had 87.51% candidate Recall@50. One position had no eligible target.
Keep hybrid order in live briefs and retain BGE as a training baseline.
This decision covers the tested hybrid shortlist and pretrained model only.

## Step 7.7 — Keep traceback promotion experimental

On 99 paired validation issues, promoting traceback locations changed 29
chunk orders. Full top-five coverage increased from 60 to 61 issues with
no losses. Recall@5 rose from 69.51% to 70.96%, while MRR fell from 0.6416
to 0.6120. All three paired intervals included zero. With one additional
fully covered issue and weaker first-hit ranking, retain the original hybrid
order for live briefs and evaluate warning thresholds against that order.

## Step 7.8 — Warn on weak hybrid starting files

Use a nonblocking notice when the first hybrid code score is strictly below
2 / 70. This cutoff maximized balanced accuracy (59.43%) among the tested
options on Run 8. Of 99 scored issues, 73 were unwarned (43 first-file hits)
and 26 warned (9 hits). It caught 17 of 47 misses. All citations remain
visible because warned issues still had full top-five coverage in 15 cases.
These are validation selection results. Recheck the cutoff when changing
retrieval. It does not apply to BM25 fallback or documentation.

## Step 8.1 — Sample across training repositories

Use seed 42 and take one candidate per active repository each round until
500 are selected. This exercises small projects more often than proportional
sampling. The pilot measures pipeline feasibility. Its project mix does not
estimate the full pool's distribution. Preserve positions through exclusions
and bind the ordered candidates to the SHA-256 of the frozen Step 5 split.

## Step 8.3 — Use old lines to label retrieval windows

Assign edits to the innermost pre-fix definition or module. Count replacements
once. For pure insertions require two nonblank neighbors in the same scope
and window. This loses some valid edits at boundaries but avoids guessing
which adjacent function owns a new block.

Choose the covering window with the most context on its shorter side in lines,
breaking ties by earlier token position. Line numbers cannot locate a change
within a long split line. Keep every affected scope as evidence but emit each
path and window once per issue so shared inputs do not receive extra weight.

## Step 8.4 — Mine negatives after scoring the full snapshot

Rank pre-fix Python windows using issue text alone. Scan positive BM25 scores
in rank order, including beyond rank 50 when needed. Reject every modified
path and exact copies of positive or already selected code. Allow distinct
windows from the same untouched file. Share seven competitors across the
issue's positives. Exclude shortfalls to avoid padding with zero-score hits.
This can reduce coverage on small projects. Untouched files may still be
relevant because the labels reflect where the historical repair was made.

## Step 8.5 — Keep the positive at index zero

Each group starts with one verified positive followed by seven negatives
in BM25 order. BGE scores each pair independently, so a fixed target keeps
the loss simple without exposing position to the model. Pass only the full
issue and the original path plus code to the tokenizer. Keep edit evidence,
labels and mining scores separate. Revisit ordering if candidates are ever
encoded together.

## Step 8.7 — Checkpoint each frozen pilot position

Use immutable checksummed JSON in the ignored local cache. Store shared
negatives once per accepted issue and keep exclusions at their original
positions. This uses more files but avoids rebuilding completed issues after
interruptions. A fixed archive size limit or verified source mismatch is a
recorded exclusion. Unresolved GitHub requests stay pending. Reject invalid
groups or changed checkpoints. Hash records in pilot order without timings.

## Step 8.8 — Use the pilot for the first validation experiment

The original pilot has 2,183 groups. Its ten largest positions supply 768.
Positions 183 and 379 share the same statement, revision and 99 groups.
Position 267 shares the statement with a different repair. Keep the earliest
exact model-input group and give equal total loss weight to each repository
and whitespace-normalized statement combination. Preserve the frozen files.
This reduces repeated supervision but gives small repairs more influence.

Defer expansion to 3,000 positions. Size limits removed 26 of 29 spaCy
snapshots and 22 of 30 TensorFlow Models snapshots. More draws under the
same limits may preserve this bias. Verify the selection and evaluate the
first fine-tuned model on the frozen validation sample before scaling.

## Step 9.4 — Keep full groups without gradient checkpointing

Two accumulated updates on eight 512-token pairs peaked at 4,141,875,200
reserved bytes, below the 5.3 GB budget. Start with BF16 autocast, frozen
word embeddings, fused AdamW and eight groups per update. Keep monitoring
memory during training because a repeated group cannot measure an entire epoch.

## Step 9.5 — Reuse Run 8 hybrid candidates

Freeze the original pre-BGE order and recover the cited windows from local
pre-fix ZIPs. This keeps candidate coverage fixed across checkpoints and
avoids loading Jina weights during training. It measures reranking quality
on that shortlist only. Use a separate timed run for end-to-end latency.

## Step 9.6 — Recover at update boundaries and select by file MRR

Shuffle with seed plus epoch. Use ordered CPU threads to share the mapped
cache on Windows. Warm up linearly for 78 updates and decay linearly toward
zero over the planned 780 updates. Save recovery state every 50 updates,
at explicit limits and around validation. An interruption can require
replaying work since the last save. Store the best model separately.

Evaluate all scored validation issues after each epoch. Keep the earliest
highest file MRR and stop after one epoch without improvement. This saves
GPU time but can miss a later rebound. The isolated four-update smoke run
uses the same warmup schedule and validates once to exercise recovery.

## Step 9.7 — Keep MLflow local and recover from training checkpoints

Use a separate SQLite database for the single local training writer. Record
metrics by optimizer step. Divide each update loss by its mean group weight
for a second diagnostic only. Preserve the weighted objective for training.
Reuse matching metric history on resume. If live logging ran ahead of a
checkpoint, retain the interrupted attempt and backfill a new run from
committed progress so replayed steps cannot mix with earlier timings.

## Step 9.8 — Evaluate the epoch 1 checkpoint

Select update 260 using the predeclared validation MRR rule. Weighted loss
fell from 1.8092 to 0.9354 in epoch 2 while MRR declined from 0.600490 to
0.565023 across 99 issues. Retain hybrid search for live briefs. Re-score
pretrained BGE with the same FP32 storage and BF16 autocast policy as
the tuned pass to isolate the effect of training on Run 8 candidates.

## Step 9.10 — Keep hybrid search in live briefs

On 99 paired validation issues, tuned BGE gained 14 full-coverage results
over pretrained BGE and lost six. Against hybrid it gained seven and lost
13. Its Acc@5, Recall@5 and MRR estimates were all lower than hybrid, though
each paired interval included zero. Estimated median latency rose from
39.06 to 484.94 ms. The additional latency has no demonstrated quality
benefit over hybrid. Keep update 260 for experiments and retain the existing
hybrid order and confidence rule. Reserve Loc-Bench for independent reporting.

## Step 10.1 — Resolve references against the selected brief

Use IDs derived from the issue number, pinned source URL and chunk UUID.
Ranks can change and unchanged chunks can recur across commits. Accept only
IDs present in the current brief and reject the entire claim's reference list
if any ID is unknown. This checks provenance, not whether the text supports a claim.

## Step 10.2 — Keep test discovery separate from the evaluated ranking

Preserve the five ranked files and confidence threshold. Suggest up to three
distinct Python tests using names and shared terms across the indexed snapshot.
This can find tests beyond the ranked files but cannot prove coverage. Quote
test commands only from pinned documentation and never execute repository text.

## Step 10.3 — Read contribution guidance directly from the pinned ZIP

Use the existing archive reader with a dedicated file selector. This keeps rules
independent of search rank and avoids reindexing. Missing archives produce a
warning. When the project lacks a guide, check the owner's public .github
repository and cite its own commit. Keep all guidance as display-only text.

## Step 10.4 — Match fixes by the closing commit

Use the GitHub closing event at the current closure time and require the same
repository and merged PR SHA. This prioritizes precision and misses manually
closed fixes or missing events. Cache checks by issue revision for 24 hours.
Commit each completed issue independently so rate limits preserve progress.

## Step 10.5 — Rank discussions independently of verified fixes

Search checked local history with a separate in-memory BM25 index. Give title
words extra weight and require overlap involving a title to limit template noise.
Show up to three discussions, including those without verified fixes. Attach
only PRs that meet the importer's closing commit criteria. These results are
historical context and never affect the five ranked files or source citations.

## Step 10.6 — Cache cited explanations and account for each attempt

Bind cached explanations to issue content, snapshot, ordered evidence, model
and prompt version. A five-minute reservation limits duplicate generation
without holding locks during HTTP. Store each attempt separately, including
failures. Keep unknown usage null and compute list-price estimates with exact
decimal arithmetic. Keep the live local brief independent of generation.

## Step 10.7 — Use the Gemini REST endpoint behind a small provider interface

Use standard-library HTTPS to avoid changing Anaconda base and to log each
attempt explicitly. Limit requests to the reviewed Flash-Lite model. Keep the
CLI offline unless the user requests the fixed sample. A key cannot establish
free-tier status, so use a project with billing disabled.

## Step 10.8 — Request structured claims and resolve references locally

Offer Gemini only IDs from the submitted public excerpts. Reject the whole
answer if any claim fails validation, before the provider records success.
Keep links under local control and show the original attempt totals on cache
hits. Citation checks establish provenance. Contributors still verify meaning.

## Step 10.9 — Keep generation explicit in the live brief

Page loads and polls only read results. An explicit POST can request a new
explanation without replacing the checklist. Click #3915 showed that a call
site can be mistaken for evidence of a helper's implementation. Prompt v2
separates reported behavior from visible code. Show a matching v1 result with
an earlier-version warning until the contributor chooses to update it.

## Step 10.10 — Keep typed questions local

Map each question to a fixed task and search the pinned snapshot locally.
Only public excerpts, issue text and matching public terms go to Gemini.
This limits nuanced follow-ups but keeps private question text out of provider
requests and PostgreSQL. Count question attempts separately from explanations.

## Step 10.11 — Keep manual progress independent of the repository cache

Key contributions by GitHub issue ID because different repositories reuse issue
numbers. Retain display metadata and stage history when an index is removed.
Record the current stage and its history event atomically. Repeated selections
do not create events, and closing an issue never marks a contribution merged.

## Step 10.12 — Report costs per completed explanation version

Aggregate retries before averaging. Report separate denominators for known
prices and latency. Keep question calls, sample checks and incomplete or
detached generations outside the averages. Use reporter steps and suggested
tests directly for broad questions when the brief already has that evidence.
