## Design system

**Direction:** a calm engineering desk. One memorable element, the patch trail. Everything else stays quiet. Use slate surfaces and muted blue accents. Dark is the default; light is one toggle away and the choice is remembered. Type: IBM Plex Sans and JetBrains Mono, self-hosted.

```css
:root {
  --h:258;
  color-scheme:dark;
  --bg:oklch(19% .012 var(--h));
  --surface:oklch(23% .014 var(--h));
  --raised:oklch(27% .018 var(--h));
  --line:oklch(34% .018 var(--h));
  --control:oklch(56% .026 var(--h));
  --muted:oklch(75% .022 var(--h));
  --text:oklch(94% .008 var(--h));
  --accent:oklch(79% .068 var(--h));
  --shadow:oklch(10% .020 var(--h) / .32);
  --warn:oklch(81% .078 78);
  --motion:180ms cubic-bezier(.2,.8,.2,1);
}
:root[data-theme="light"] {
  color-scheme:light;
  --bg:oklch(97% .006 var(--h));
  --surface:oklch(100% 0 0);
  --raised:oklch(96% .010 var(--h));
  --line:oklch(89% .014 var(--h));
  --control:oklch(60% .028 var(--h));
  --muted:oklch(46% .026 var(--h));
  --text:oklch(25% .024 var(--h));
  --accent:oklch(44% .087 var(--h));
  --shadow:oklch(32% .032 var(--h) / .12);
  --warn:oklch(42% .078 60);
}
```

### The 17 rules (check all after every UI step)

1. **Fewer alignment lines:** one shared left edge per column; a 4/8 px spacing scale.
2. **Meta tags and preview image:** title, description, Open Graph, Twitter card, theme-color, favicon and a 1200×630 PNG, in the base template's `<head>`. Use an absolute image URL if ever deployed.
3. **24 fps or more:** animate only `transform` and `opacity`, so motion stays smooth.
4. **All shades the same hue:** neutrals and accent come from `--h`. Only error, warning and success may differ.
5. **Buttons on one line:** short labels with `white-space: nowrap`. On narrow screens stack the buttons.
6. **Eased gradients:** wherever a gradient is used, give it several stops along an ease curve.
7. **Slashed zeros in code:** `font-variant-numeric: slashed-zero`; confirm it renders.
8. **Fade overlaps as a group:** set opacity on the parent, not on each overlapping child.
9. **Highlights stick out:** highlighted lines extend past the text edge using negative margin plus equal padding, so text stays aligned.
10. **Dark and light:** test every state in both, with WCAG AA contrast.
11. **Keep the focus ring:** visible `:focus-visible` outline on every control.
12. **Nothing scrolls sideways:** test at 360 px. Wrap long code lines and paths.
13. **No thin small text:** minimum 13 px and weight 400.
14. **Urgency in words:** "Someone is already working on this", never just a red dot.
15. **Full screens in svh:** `min-height: 100svh`.
16. **Tint shadows on color:** use `--shadow`, not black.
17. **Hang the quote marks:** `hanging-punctuation: first`. Only some browsers support it; add no workaround.

### Motion

Three interactions only, all with CSS and HTMX. Animate `transform` and `opacity` for 120–240 ms with `cubic-bezier(.2,.8,.2,1)`. Honour `prefers-reduced-motion`. No custom animation code in JavaScript.

| Interaction | Where | Requirement |
|---|---|---|
| Toggle squash | Theme and filter toggles | Thumb stretches while pressed (`:active`); uses `role="switch"` |
| Skeleton handoff | Issue board and brief | HTMX loading indicator; skeleton matches the layout and fades as one group |
| Button to progress | Index repository, Analyse issue | Polls the backend for real stage names; handles failure and retry |

Use a native `<select>` for sorting, a normal search field and `hx-confirm` for deletion.

### Shared screen rules

1. Place the page action at the right of the title and the form submit at the bottom left. Use one primary action per view.
2. Keep visible labels above fields. Use placeholders only for hints.
3. Explain how to fix an error beside its field. Configure HTMX `responseHandling` to swap in 4xx and 5xx error fragments.
4. Preserve scroll by swapping only the changed content. Keep filters and sort in the URL so Back restores them.
5. Show named indexing and analysis stages with failure and retry states.
6. Show selected navigation, switch, sort and stage states without relying on colour. Use `aria-current`, native checked/selected states or `aria-checked` as appropriate.
7. Separate destructive actions, give them danger styling and confirm the named target.
8. Explain why repositories, matching issues, contributions or results are empty and give a next action.
9. Disable actions during requests with `hx-disabled-elt` and show a reason beside the disabled action.
10. Limit prose to `max-width: 70ch`.
