# Overnight report, 20-21 Dec 2026

Branch `readme-submission-fixes` (draft PR #3). Nothing was merged, force-pushed, tagged or released, and repository
visibility was not changed. No `data/`, token, `.env`, `.vercel/` or `kaggle.json` file was committed, and no dataset
was downloaded. Every decision, with its time and reason, is in [OVERNIGHT_LOG.md](OVERNIGHT_LOG.md).

## Commits pushed

| Commit | What |
|---|---|
| `d712f3b` | P16 counts crossings in both directions, downscales HD clips, and adds an optional fragment merge |
| `8af8ff5` | Merge gap chosen on synthetic tuning seeds 20-27 only: 0 px (merging is off); overnight log started |
| `66b68d9` | P16 seed provenance re-recorded (numbers unchanged); the public-footage report keeps the direction tallies |
| `0ee5f07` | The public-footage text says "both directions" and why the counter over-counts |
| `68d8b05` | Real clip rerun once: 12 counted vs 4 true (+200%); review fix: K scaled with the HD downscale |
| `ae42b03` | P16 seed provenance re-recorded (numbers unchanged) |
| `0b7bbd5` | README: architecture, pipeline, added value |
| `e9a6076` | Static demo: rebuilt with impeccable |
| (this report) | Morning report and final checks |

CI status: see "Final state" at the end.

## Task 0: P16 (done)

`prompts/final_code_batch.md` does not exist, so the list in the instructions was used.

- **Both directions:** done. Crossings are counted both ways, with a tally for each direction.
- **Fragment merge:** chosen on synthetic seeds only. Every positive gap raised the synthetic count error, from 4 at
  0 px to 28 at 32 px, so the chosen gap is 0 px and merging is off.
- **HD downscale:** frames wider than 820 px are scaled down. The calibration K is now scaled to match, which the
  review caught.
- **One real-clip run:** 12 counted vs 4 true (+200%), 7 down and 5 up, not retuned. This is worse than the earlier
  8 vs 4, which counted only downward crossings: counting both directions exposes the fragment over-count in full.
- **TA wording:** already in `3e78c53`.

## Task 1: README top (done)

- **Pitch, diagram, pipeline view, "What is built" box:** added. The mermaid diagram is drawn from the code's
  imports and parses with mermaid-cli.
- **Data limitations box:** moved up to sit beside them.
- **MCP example:** a real stdio call, recorded in `reports/mcp_example.json` and checked by a test.
- **Claims:** six new manifest claims guard the new numbers.
- **Review fixes (4):**
  - Project 7's claim is `verified_local`, because REAL_DATA_RESULTS.md carries it forward from a local run.
  - Each baseline is named: lab 10 has an MLP and lab 11 a CNN trained from scratch, not a classical baseline.
  - The MCP server is described as built on the low-level `mcp` SDK. "From scratch" would have overstated it.
  - CI on push re-runs the 18 projects and the eight classical labs, not labs 10 and 11.

## Task 2: demo app (done; not deployed)

- **Audit before the rebuild:** impeccable scored the old page 13/20 ([IMPECCABLE_AUDIT_BEFORE.md](IMPECCABLE_AUDIT_BEFORE.md)).
- **Finish review:** two rounds, then the detector came back clean.
- **Browser check (Playwright, Chromium):**
  - No console errors.
  - CLS 0.
  - No overflow at 375 px.
  - Every image has alt text.
  - The ISP renders.
  - The flower demo returns a top-5 prediction.
  - The filter works.
  - The first Tab reaches "Skip to content".
- **Page weight:**
  - First view: about 75 KB.
  - Fully scrolled: about 220 KB.
  - On the first Classify only: model 9.0 MB plus runtime 11.3 MB.
- **Bug fixed:** `ort.min.js` requested a WebGPU/JSEP wasm file that was never shipped, so the classifier failed
  with "no available backend". It now uses `ort.wasm.min.js`. The private HF Space deploy most likely had the same
  failure.
- **Screenshots:** [static-demo-desktop.png](static-demo-desktop.png) and [static-demo-demos.png](static-demo-demos.png).
  The sticky header shows over the demos screenshot because it was cropped from a scrolled page.
- **Not shipped, on purpose:**
  - A flower sample photo. Flowers-102 images are dataset images, so publishing one would be a decision about
    publishing data. The sample button uses the committed project 11 figure instead.
  - A root `PRODUCT.md`. It is kept in the git-ignored `.impeccable/`.

## Task 3: Vercel (STOPPED: login missing)

The `vercel` CLI is not installed globally, no auth file exists, and `npx vercel whoami` says "Logged out." Nothing
was deployed, so there is no live URL, and the README has no URL to add. I did not use `vercel deploy --temporary`:
it would create an unclaimed public deployment you never asked for.

`space-static/vercel.json` is ready and is copied into the built site. It sets content types for `.onnx` and `.wasm`,
revalidation for the model and pages, and a one-day cache for the runtime and images.
[DEPLOYMENT.md](../../space-static/DEPLOYMENT.md) has the full sequence.

## Every number shown in the README top and on the demo, with its source

| Where | Number | Source file |
|---|---|---|
| README pipeline, demo card 2 | 96.5% of 1260 frames (project 2, no ground truth) | reports/PUBLIC_FOOTAGE_RESULTS.md, reports/public_footage_results.json |
| README pipeline, demo card 7 | 80.5% on 891 bays (project 7; 30 car parks in README) | reports/REAL_DATA_RESULTS.md, reports/real_data_results.json |
| README pipeline, README Result line, demo card 13 | 85.3% vs 41.1% (project 13) | reports/REAL_DATA_RESULTS.md, reports/real_data_results.json |
| README pipeline, demo card 17 | MAE 30.76 vs 68.51 (project 17) | reports/REAL_DATA_RESULTS.md, reports/real_data_results.json |
| README box, demo card 16, milestone 4 README | 12 counted vs 4 true (+200%), 7 down / 5 up | reports/PUBLIC_FOOTAGE_RESULTS.md, reports/public_footage_results.json |
| README "What is built", demo MCP transcript | 7 coins worth EGP 5.00; true 5.5; value error 0.5; 20 tools | reports/mcp_example.json (synthetic scene) |
| README Result line | RMS 0.415 px, focal within 0.29% (unchanged) | reports/LABS.md |
| Demo card 14 | 87.1% characters, 20.0% words | reports/real_data_results.json |
| Demo card 15 | 55.1% vs 56.1% | reports/real_data_results.json |
| Demo card 18 | 70.9% vs 68.3% always-normal; sensitivity 53.6% | reports/real_data_results.json |
| Demo cards 1, 3-6, 8-12 | the SCOREBOARD "Result" text, verbatim, labelled "Synthetic scene" | reports/SCOREBOARD.md |
| Demo flower panel | 88.5% on 200 validation images | model/flower_manifest.json, written by space/export_flower_onnx.py; equals lab 11's 88.5% in reports/LABS.md |

README numbers are guarded by `scripts/check_claims.py` (28 claims). Demo numbers are guarded by
`tests/test_static_site.py`, which checks every number on a card against its evidence file.

## What you must do next

1. **Deploy (Task 3).** In a terminal at the repository root:
   ```bash
   npm i -g vercel
   vercel login
   npm install --prefix outputs/static-runtime --ignore-scripts --no-audit --no-fund onnxruntime-web@1.22.0
   python space/flower_demo.py --out outputs/flower-demo
   python space/export_flower_onnx.py
   python scripts/build_static_site.py
   cd outputs/static-publish
   vercel deploy          # preview: open it, classify an image, check the console
   vercel deploy --prod
   ```
   On the first deploy, accept the defaults: no framework, no build command, and `.` as the output directory.

   **Who can see it.** With Vercel's default protection, preview URLs need a Vercel login and the production URL is
   public. To change that, go to Project → Settings → Deployment Protection. Then add the production URL to the top
   of the README and to `space-static/DEPLOYMENT.md`, or ask me to.
2. **Decide on the private HF Space.** It most likely has the JSEP runtime bug. Re-running "Deploy free private
   Static Space" from main after merging fixes it.
3. **Read the P16 result.** Counting both directions made the public-clip error worse (+200%). The root cause is
   background subtraction splitting each car into several blobs. A fix needs a detector that does not fragment, for
   example a longer MOG2 history with a size-aware merge validated on more synthetic seeds, or a learned detector.
   That is your decision, not an overnight one.
4. **"13-lab portfolio".** The repository has 10 labs, so the README says ten. If three more labs exist somewhere,
   they are not in this repository.

## Final state

- **Final /code-review** (medium) over 3e78c53..HEAD: no important findings. The earlier reviews found 7 real issues
  (1 in Task 0, 4 in Task 1, 2 in Task 2), and all 7 were fixed before their push.
- **Checks:** pytest 206 passed; node `test-isp.mjs` and `test-ui.mjs` pass; check_claims 28 claims, 0 mismatches;
  check_links 0 broken; scan_secrets 0 findings.
- **CI:**
  - Green (5/5) on `ae42b03`, `0b7bbd5` and `e9a6076`.
  - For the commit that adds this report, see the PR checks. It changes only docs/internal.
