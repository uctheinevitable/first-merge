# UI improvements after Step 1

Polish the existing screens. Use HTMX, Jinja and CSS only, with no new JavaScript or dependencies. Keep the colour tokens, fonts, navigation, three interactions and sample data. Do not start Step 2.

## Fix what the screenshots show

**All pages**
- Add `html { scrollbar-gutter: stable; }`. Content currently shifts sideways between pages that scroll and pages that don't.
- Tighten header and title spacing so the first content starts much higher.
- Toggles: the off track is bright and looks on. Off = dim track, knob left. On = accent track, knob right.
- Remove the "Local indexes" and "Retrieval quality" labels above titles. Keep "Sample data" where sample data is shown.

**Issues**
- Add visible labels "Search issues" and "Sort by". Remove "Sorted by activity".
- Remove the circle icon on each row; it looks like a radio button.
- Make rows more compact. Replace "Open brief →" with "Open brief".
- Show "Reset" only when a filter or search is active.

**Repositories**
- Use one name for the action: "Add repository" (button and heading). Progress text says "Indexing".
- Make "Delete index" a smaller danger-styled button, below a divider, with a confirmation naming the repository.

**My contributions**
- Replace the six separate buttons with one connected stage control. Mark done stages and the current one with a tick or text, not colour alone. No solid primary fill.
- Update only the changed card with HTMX, and show "Stage 1 of 6".
- Issue titles: normal text colour, underline on hover and focus.

**Evaluation**
- Replace the four "Awaiting evaluation" rows with one table: method, Acc@5, Recall@5, MRR, latency, each "—" until measured.
- Replace "scheduled for Step 5" with what the user will see and how to run it (say it is not available yet).
- Put clue-type results and failure analysis in separate sections.

## Rules for every screen (also add to `docs/design.md`)

1. **Main button same spot:** page action at the right of the title row; form submit at the bottom left of its form. One primary button per view.
2. **Labels above inputs:** always visible; a placeholder is not a label.
3. **Errors explain the fix:** next to the field, e.g. "Enter a URL like https://github.com/owner/repo". HTMX ignores 4xx/5xx responses by default, so configure `responseHandling` to display them.
4. **Preserve scroll position:** swap only what changed. Keep filters and sort in the URL so Back restores them.
5. **Show progress:** named stages for indexing and analysis, with failure and retry states.
6. **Selected states:** nav, toggles, sort and stages are clear without colour alone; use `aria-current` or `aria-checked`.
7. **Separate destructive actions:** apart from normal actions, danger style, confirmation.
8. **Empty states teach:** say why it is empty and what to do next (no repositories, no matching issues, no contributions, no results).
9. **Explain disabled buttons:** visible reason beside the button. Disable during requests with `hx-disabled-elt`.
10. **Readable line length:** `max-width: 70ch` on prose.

## Done when

- Both themes work, and nothing scrolls sideways at 360 px.
- Keyboard focus is visible on every control.
- Switching pages causes no sideways jump.
- Changing a contribution stage keeps the scroll position.
- You give me the commands to run and a short list of what to check.
