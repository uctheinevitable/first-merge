## Database

- PostgreSQL holds structured data and app state; Qdrant holds code, doc and issue vectors (separate collections); `bm25s` holds the keyword index; MLflow tracks experiments; the file system holds snapshots, weights and caches (all git-ignored).
- `psycopg` 3, parameterised plain SQL, no ORM. Numbered `.sql` migrations applied once by a small runner. Tests use `firstmerge_test`.
- Teach PostgreSQL along the way: note SQL Server differences in one line.
- One stable chunk ID across PostgreSQL, Qdrant and BM25: a UUIDv5 from repository, path, symbol, line range and content hash. Qdrant accepts only UUIDs or unsigned integers as IDs.
- Qdrant local mode allows one process and may slow down on large collections. Report warnings. Evaluation can use exact in-memory search from the embedding cache.
- Create tables only when a step needs them:

| Area | Tables |
|---|---|
| Repositories | `repositories`, `repository_snapshots`, `files` |
| Code | `chunks`, `documentation_sections` |
| GitHub | `issues`, `pull_requests`, `issue_pr_links` |
| Contribution | `contributions`, `contribution_history`, `briefs` |
| Evaluation | `evaluation_runs`, `evaluation_results`, `retrieval_predictions`, `retrieval_measurements` |
| Operations | `llm_calls`, `model_pricing`, `indexing_jobs` |

## Local dense code search

Run `python -m backend.retrieve.dense` twice after caching the Jina weights.
The default selects the smallest latest indexed snapshot with Python chunks
and an open issue. Supply a snapshot ID and issue number as two positional
arguments to repeat a particular search. Run one process per index folder.

Each folder under `caches/qdrant/` holds a code collection keyed by its
ordered chunk IDs and passage embedding keys. Changing the input set creates
a new folder. Old folders still occupy disk space. Identical passage vectors
can be recovered from `caches/embeddings/` without running the model again.
PostgreSQL resolves the ranked UUIDs against the requested snapshot. Inspect
the printed commit, paths and line ranges in `ml/notebooks/08_dense_search.ipynb`.

## Live contribution briefs

After caching the Jina weights, run `python -m backend.index.pipeline OWNER/REPO`
to index a public repository with the selected 480-token windows and 64-token
overlap. To convert a known snapshot offline, use
`python -m backend.index.pipeline --cached-id SNAPSHOT_ID`. This replaces
the old Python boundaries in that snapshot using the original local ZIP.
The repository, commit and issue cache stay unchanged. Use `--ast` for the
original keyword-only boundaries. Opening a brief never reindexes PostgreSQL.

Run `python -m backend.brief.first SNAPSHOT_ID ISSUE_NUMBER` or select the
issue on the board. The first hybrid search builds local vectors and can take
longer than subsequent requests. The web worker reuses one offline encoder
and closes the Qdrant folder after each search. Avoid querying the same index
from another process at the same time. If the model or vector store is
unavailable the brief identifies the BM25 fallback. Documentation uses its
own BM25 results. The shown code files come from the best chunk per path in
the first 50 candidates. An excerpt can start or end partway through a line.

## Manual contribution tracker

Migration 007 adds one contribution per GitHub issue ID. Choose **Track
contribution** on a live brief to enter Exploring. The six stages are manual
and local. Skips and corrections are allowed. Each actual change updates
the current stage and appends a timestamped event in one transaction.

Deleting a repository index retains tracked issue IDs, names, numbers, titles
and stage history. The tracker uses the latest cached metadata when available
and the saved identity otherwise. Sample cookies only affect
`/preview/contributions` and are never imported into the live tracker.

## Closed issue history

After migration 005, run `python -m backend.ingest.history OWNER/REPO --limit 20`.
The CLI checks recently updated closed issues, excluding PRs. A larger limit
expands the same window up to 100 issues. This is a sample of recent activity.
An unchanged issue revision reuses its completed lookup for 24 hours. Rerun
after a rate limit to resume. Each completed issue commits independently.

Keep the board's refresh timestamp separate. For historical fixes require
a closed issue with a completed check, a link marked `closes_issue`, and a
merged PR from the same repository with the same closing and merge SHA.
A missing link means no verified match in the imported evidence. A reopened
issue loses its previous closure metadata and verified closing links.

## Explanation cache and call accounting

Migration 006 adds `briefs`, `llm_calls` and `model_pricing`. Inspect the local
counts and latest rates with `python -m backend.brief.accounting`. This command
does not contact a provider or generate a brief.

Use an idle connection so each short transaction commits before network I/O.
Call `backend.brief.cache.acquire` with the current brief, model and prompt
version. Reuse a returned explanation. If another worker holds the reservation,
wait for a result or keep the local brief. Only the token holder may generate.
Use `cache.publish` for cited claims and `database.queries.briefs.finish` with
`None` to release after a provider failure. Abandoned reservations expire after
five minutes. A replacement owner prevents a late writer from overwriting its result.

Use `database.queries.accounting.begin` and `finish` once per HTTP attempt.
Include retries, count output thinking tokens once and leave unavailable counts
null. Keep questions and agent calls separate from generation totals. Latency
is the sum of attempt durations, excluding waits between retries. Call rows
survive repository removal without a brief reference or any prompt text.

Append price changes as new rows. The standard rates come from
[Google's pricing page](https://aistudio.google.com/docs/pricing#gemini-3.5-flash-lite).
Display the currency and label the result "estimate at list price". Missing
usage or an unpriced response model leaves the total cost unknown.

## Gemini provider check

Use a [Google AI Studio key](https://aistudio.google.com/apikey) from a free-tier
project with billing disabled. FirstMerge cannot determine billing status from a
key. Keep `GEMINI_API_KEY` and `GEMINI_MODEL=gemini-3.5-flash-lite` in the local
`.env`. Free-tier prompts may be used for product improvement. Supply only public
repository data and keep trusted application instructions separate.

Run `python -m backend.brief.gemini` to check configuration offline. Add
`--live` to send a fixed sample issue and log the attempts in `llm_calls`
without creating a cached brief. The sample uses a null brief ID. Exclude
unattached calls from per-brief averages. Use `python -m backend.brief.accounting`
to inspect totals. The client makes at most three attempts, stops on a daily
quota signal and returns control for delays longer than 60 seconds. Retry
the same operation after the indicated wait or daily reset.

## Cited explanations

Run `python -m backend.brief.first SNAPSHOT_ID ISSUE_NUMBER --explain` for a
public issue. Without the flag the CLI skips explanation generation. On a
cache miss Gemini receives the issue title, the first 4,000 body characters
and selected public excerpts with paths and evidence IDs. Long chunks use
their keyword previews. Agent instruction files, the guidance section and
similar discussions are excluded from the generation request.

Each claim must cite one to three distinct IDs from this request. FirstMerge
checks the references before logging success and again on cache reads. These
checks establish where to look. Read the linked lines to verify the claim.
If generation fails, inspect the local brief and retry after resolving the
reported problem. Repeat an unchanged successful command to check the cache.
The usage shown on a hit is the original generation history, including retries.

Opening a live brief reads the cache without reserving a generation or calling
Gemini. The page labels a compatible v1 explanation as an earlier version when
no v2 explanation exists. Select **Update explanation** to request v2. The CLI
flag `--explain` always requests the current version. Refreshing the page or
polling the explanation panel never starts a generation.

## Issue questions

The side panel searches the selected snapshot with BM25. Question text stays
in the local analysis job. The provider receives a fixed task, terms from public
sources, issue text and selected excerpts. This limits the precision of nuanced
questions. Name a symbol or test to narrow the search. Without Gemini, inspect
the local matches. The panel remembers only its last question and answer.

Question attempts use `llm_calls.purpose = 'question'`. The displayed totals
cover all question attempts for the current brief version. A question can
create the accounting identity in `briefs` before any explanation exists.
It never reserves generation or changes the cached explanation.

## Brief cost reporting

The Evaluation page and `python -m backend.brief.accounting` read the same
ledger. Each completed explanation cache entry counts once. Prompt versions
can produce separate entries for the same issue. Reading an existing result
adds no attempts. Sum generation attempts per entry before computing means.
The timer measures model attempts, excluding retrieval and backoff waits.

Cost and latency have separate coverage counts. If an attempt has no usage
or no applicable price, exclude the whole entry from the cost mean. Keep its
time when all durations are known. Never average multiple currencies together.
Other attempts include standalone provider checks, incomplete generations,
agent calls and detached generation records. Questions have their own count.

## Evaluation storage

Migration 003 stores one run per method and sample. Record the dataset revision,
manifest SHA-256, seed and hardware. Include chunker version, retrieval depth,
model revisions and checkpoint when applicable in the settings JSON object.
Keep credentials, issue text and patch content out of run metadata.

Migration 004 adds one optional measurement row per scored vector result.
The runner commits indexing time, peak CUDA allocations, token truncation
and scratch usage alongside the result and both rankings. An older BM25 run
has no measurement row. CPU peak CUDA usage is null. Per-run embedding files
are retained outside the scratch folder and excluded from scratch byte totals.

Use `database/queries/evaluation.py` to write one outcome per instance. Pass
distinct original target paths and ranked chunks in best-first order. Keep both
candidate and final lists, even when BM25 uses the same order for each.
Use a short transaction per issue and commit before processing the next one.
If an outer transaction exists, the helper's transaction is a savepoint.

A completed run accounts for the expected number of instances. Report errors
and no-target exclusions separately. Recompute summary metrics from scored
counts and timings rather than averaging rounded percentages. Historical
predictions retain their own citation coordinates after snapshot cleanup.

Keep historical indexing isolated from live snapshot selection. The live
brief uses the newest indexed snapshot, which could otherwise be a pre-fix commit.

## Indexing cost

- Cache by content at three levels: file hash → AST chunks (plus chunker version) → embedding (plus model revision).
- Training negatives come from BM25, so training snapshots need no dense embeddings.
- **Before any bulk job, index one repository** and record files, chunks, time and disk use. Estimate the total and check free space.
