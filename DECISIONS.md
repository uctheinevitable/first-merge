# FirstMerge decisions

## Step 2.1 — GitHub identity and cache freshness

Use GitHub IDs for relationships and enforce issue and PR numbers per repository.
Store labels and assignee logins as text arrays because the board only needs membership checks.
Track complete issue refreshes separately from PR-link checks. The no-open-PR filter
requires a current, complete link check and no linked open PR. Invalidate the check
when refreshing issue data without refreshing its links.
