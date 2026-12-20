# impeccable audit and critique: space-static before the rebuild (20 Dec 2026)

Target: `space-static/` (index.html, style.css, app.mjs, isp.mjs) at `ae42b03`. Code-level audit plus the bundled
detector (`impeccable detect space-static`: 1 finding). No PRODUCT.md exists; the brief in the overnight
instructions stands in for it.

## Audit health score

| # | Dimension | Score | Key finding |
|---|---|---|---|
| 1 | Accessibility | 3 | The four ISP canvases have no accessible name (only a visual figcaption); the sliders do not expose their value |
| 2 | Performance | 3 | `ort.min.js` (ONNX Runtime) loads on every visit, although the model loads only on demand; the ISP re-renders on every `input` event without frame throttling |
| 3 | Theming | 2 | Every colour is a hard-coded hex in one minified line; no tokens, no dark scheme |
| 4 | Responsive design | 3 | The auto-fit grid holds at 375 px; slider thumbs are the browser default (about 16 px tall), below the 24 px target size |
| 5 | Implementation integrity | 2 | Detector: hero eyebrow chip ("COMPUTER VISION • CSE381 / CSE5635" above the h1). The page does not say what the repository is: no link to the repo, the milestones or the 18 projects |
| **Total** | | **13/20** | **Acceptable: significant work needed** |

## Findings

- **[P1] The page does not present the project it belongs to.** index.html. Integrity. A visitor sees two demos and no
  link to the repository, the four milestones or the 18 projects, so the demo cannot serve as the portfolio's front
  door. Fix: hero with links, plus a project gallery. Command: shape / new-work.
- **[P2] Canvases have no accessible name.** index.html, `<canvas id=original|bayer|demosaic|corrected>`. WCAG 1.1.1.
  Screen readers announce nothing for the four stages. Fix: `role="img"` with an `aria-label` per stage.
- **[P2] Slider values are invisible.** index.html, `#red #blue #gamma`. Users cannot read the current gain. Fix: an
  `<output>` next to each slider.
- **[P2] Runtime loaded eagerly.** index.html `<script defer src="./runtime/ort.min.js">`. Performance: the full ONNX
  Runtime is fetched before anyone asks for a prediction. Fix: inject the script on the first classify click.
- **[P2] ISP renders on every input event.** app.mjs `render` on `input`. Fix: coalesce with `requestAnimationFrame`.
- **[P2] Small slider targets.** style.css has no range styling. WCAG 2.5.8. Fix: a 24 px or larger track hit area.
- **[P3] Hard-coded colours, no tokens.** style.css. Fix: CSS custom properties.
- **[P3] Eyebrow chip above the h1.** Detector warning. Fix: drop the tracked-caps kicker.

Positive: honest copy ("This is not a physical RAW sensor capture", "Images outside these 20 labels may receive
misleading scores"); race-safe upload and inference (generation counter); file type, size and pixel limits; live
regions for status; the validation metric is read from the model manifest, not typed in.

## Critique (UX)

- **Purpose.** Operate mode inside a Read page: a portfolio front door with two tools. It currently reads as a lone
  tool page, so the visitor never learns the work behind it (18 pipelines, the toolkit, the MCP server).
- **Hierarchy.** The upload section sits before both demos and governs both, which is right; but the classify result
  appears far below the ISP stages on a phone, so the effect of "Run inference" is off-screen. Put the prediction
  next to its button.
- **Feedback.** There is no sample image: a visitor without a flower photo cannot try the classifier. Add one built-in
  sample (from the repo's own committed assets, no new data).
- **Trust.** Numbers appear only after inference; the gallery should show each project's headline with its data
  label (real / public / synthetic) and link to the evidence file.

Recommended order: shape the new page (hero, demos, gallery, architecture, limitations), harden (lazy runtime,
labels, outputs), then polish.
