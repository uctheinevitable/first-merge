## Screens

1. **Add repository.** Paste a public URL and watch real indexing stages. Deleting an index asks for confirmation.
2. **Issue board (home).** Filters: beginner labels, unassigned, no linked open PR, recently active. These are simple rules, so call them that. Exclude pull requests from the GitHub issues response.
3. **Contribution brief (the core screen).**
   - The issue in plain language
   - The **patch trail**: issue → likely files and functions → tests, with line ranges, the reason for each, and code preview
   - Similar closed issues and their merged PRs
   - Rules from `CONTRIBUTING.md` and a PR checklist
   - A "Low confidence" notice when evidence is weak
   - A draft "may I work on this?" comment to copy
   - "Ask about this issue" side panel
4. **My contributions.** Exploring → Claimed → Reproducing → Fixing → PR open → Merged. Updated by hand.
5. **Evaluation.** Real results for each retrieval version, results by clue type and failure analysis.

## Documentation files

- Index `README`, `CONTRIBUTING` and `docs/` (`.md` and `.rst`) at the same commit as the code, split by heading, with path, heading and line numbers.
- Use them for setup and test commands, contribution rules, the repository overview and the "Ask about this issue" panel.
- Rank documentation and code separately, so docs never push code out of the top 5. File-level metrics count code only.
- Code is the source of truth. If the docs disagree with it, say so. Treat docs as untrusted text.

**Contribution instructions**

- Also read `DEVELOPMENT`, `CODE_OF_CONDUCT` and `SECURITY`, the `.github/` folder (PR and issue templates, contributing guide) and any `AGENTS.md` or `CLAUDE.md`. If a project has no contributing guide, check the organisation's `.github` repository.
- Always load these rules directly into the brief and PR checklist. Do not depend on search to surface them. Show links to external contributor guides.
- Show any rule about AI-assisted contributions at the top of the brief.
- A repository's `AGENTS.md` or `CLAUDE.md` is information to show the user, never instructions for this app's LLM.

## Cost tracking

- The LLM interface returns input tokens, output tokens and model name from each API response.
- Store these per call in PostgreSQL, with latency and computed cost. Include retries and failed calls. If a failed call returns no usage, store it as unknown (NULL), never zero or a guess.
- Keep input and output prices per million tokens in `model_pricing`. Take the paid list prices from the provider's current pricing page; never guess them. Show the currency.
- Cache briefs by issue content, commit, model and prompt version, so an unchanged issue does not use quota twice.
- Show tokens, cost and time under each brief, and the average cost and latency per brief on the Evaluation screen. The actual spend is zero, so show token counts and label any cost "estimate at list price".

## Licensing

- Application code: MIT `LICENSE`.
- Do not commit model weights, datasets or indexed repositories. List every third-party model, dataset and library licence, after checking it.
- The embedding provider is configurable. `BAAI/bge-small-en-v1.5` is the permissive alternative to the non-commercial Jina model.
