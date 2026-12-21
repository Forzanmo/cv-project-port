# Handoff: what is done, and what is still left

> Picking up after 17 December 2026: start from [`HANDOFF_SESSION_2026-12-17.md`](HANDOFF_SESSION_2026-12-17.md),
> which lists what that session finished, the one task it left unfinished (`reports/LABS.md` still lacks the
> lab 12b variability evidence), and the traps it hit.

> Portfolio preparation update: the owner has confirmed a private monorepo, evidence-based reflections, and a private Hugging Face staging target. For the new staged model-training and deployment workflow and current checklist see [PORTFOLIO_READINESS.md](PORTFOLIO_READINESS.md); the historical handoff below predates these changes. Do not use its old one-command deployment sequence.

Updated after a working session that cleared most of Part C. Repo:
https://github.com/Forzanmo/cv-project-port | Status per requirement: [`COMPLIANCE.md`](../COMPLIANCE.md)

**Setup**

```bash
git clone https://github.com/Forzanmo/cv-project-port && cd cv-project-port
python -m venv .venv && source .venv/bin/activate      # Windows: .venv\Scripts\activate
pip install -r requirements.txt
pytest                                                  # 69 tests, ~4 min
```

Python 3.13. Run a project from Python (`run` returns `.summary`, `.metrics`, `.images`, `.frames`):

```python
from cvkit import registry
registry.load_all()
r = registry.get(1).run(image="my_photos/page1.jpg")
print(r.summary); print(r.metrics)
```

To regenerate numbers:

```bash
python -m reports.benchmark 2                                  # CI scoreboard (synthetic)
CVKIT_BACKBONE=torch CVKIT_BACKBONE_STRICT=1 \
  python scripts/real_data_results.py                          # real-data results
python -m labs.run_all                                         # lab results (add --heavy for labs 10/11)
```

`CVKIT_BACKBONE_STRICT=1` makes a broken torch install raise instead of silently reverting to classical
features. The silent fallback is how the "no pretrained CNN anywhere" gap stayed invisible for so long —
leave it on.

---

## Done since the last handoff

**C1 — the pretrained backbone now actually runs.** `pip install -r requirements-torch.txt`, then
`CVKIT_BACKBONE=torch`. Every Tier-3 number in [`reports/REAL_DATA_RESULTS.md`](../../reports/REAL_DATA_RESULTS.md)
is from a frozen ImageNet MobileNetV3. Project 13 went 69.7% → **85.3%** (baseline 41.1%). Project 15 did
**not** improve (53.6%, slightly below its own classical baseline) — see below, that is a real finding.

**C2 — project 18 runs on real medical data.** RetinaMNIST downloaded from Zenodo, all five severity
grades. The pool now spans all of MedMNIST's splits, because stratifying a single 400-image split left two
images in some grade cells. Detection tracks severity: 33% of grade 1 caught, 71% of grade 4.

**C3 — face detection added to project 15.** A Haar frontal-face crop stage runs before the classifier and
reports its hit rate (86.1%). It also fixed a real bug: `image_folder` sorts class folders alphabetically,
so `data/deepfake/{fake,real}` makes **fake = 0**, while the synthetic stand-in makes fake = 1. The code
had `occlusion_class=1` hard-coded, so the occlusion map and the per-difficulty recall were describing the
*real* images. The fake class index is now looked up from the class names.

**C4 — project 17 has a learned density model.** Three arms: global edge density (MAE 68.5), ridge on
hand-made cell statistics (65.6), and ridge on frozen-backbone features per cell (**30.8**). The brief's
"lightweight CNN density-regression approach", and it more than halves the error.

**C5 — the smaller gaps:**
- *Brief 6:* the template match is now driven by Hough lines. Two arms compete (Hough-line intersection of
  the white lines, and the colour-segmented floor); each candidate quad is scored by warping the line mask
  into template space, and the better one wins. Repaint the court green and the colour arm fails while the
  Hough arm still finds it.
- *Brief 7:* MOG2 runs alongside edge density, each cue's accuracy reported separately, and the union beats
  edge alone (96.7% → 98.3%). Takes a `calibration.npz` and undistorts before reading the bay ROIs.
- *Brief 11:* every app tab now has a stage slider over `Result.frames`; the gallery moved into a collapsed
  panel. `phone_jpeg=` takes a real phone JPEG, and with none supplied the metrics say plainly that the
  PSNR is round-trip loss, not a comparison against a phone ISP.
- *Brief 16:* the speed scale is derived from `calibration.npz` and the mounting height. The assumed
  0.06 m/px turned out ~4× too large (27 km/h became 6 km/h).
- *Brief 17:* rate-of-increase reads `data/crowd.mp4` when you supply one; `rate_source` says which it used.
- *Brief 1:* `quad_from_hough` rewritten. It now builds several candidate quads and scores each by how much
  of its border lies on an edge, with a small area tie-break. **Mean corner error 18.6 px → 1.9 px; worst
  page 57.2 px → 3.2 px.**
- *Brief 9 (bonus):* the OCR stretch goal — the one that had never been run — has now been run, with
  easyocr on CPU. 98.6% → 99.3% character accuracy clean, 90.2% → 91.0% under shadow, and 93.8% → **92.4%**
  at night, so the correction stage helps shadow and hurts night. Under harsh sun the card is not located
  at all. The old 8.7% figure was a scoring bug: the full OCR output was compared against the card's title
  alone.

**C6 — the guide's lab milestones are in.** New [`labs/`](../../labs) tree, ten labs grouped into the guide's
four milestones, results generated into [`reports/LABS.md`](../../reports/LABS.md), the eight light ones run in
CI and covered by `tests/test_labs.py`. Headlines:

| Lab | Result |
|---|---|
| 1 Filtering/pyramids | hand-built kernel matches `cv2.getGaussianKernel` to 3e-17; pyramid reconstructs losslessly |
| 2 Canny+Hough lanes | Canny and Hough are flat across their whole sweep; the **ROI trapezoid** is the fragile stage (100% → 75%) |
| 3 Harris from scratch | correlates **1.0000** with `cv2.cornerHarris` using OpenCV's own box window |
| 4 SIFT/ORB ablation | ratio test lifts SIFT precision 23% → 67%, ORB 16% → 69%; full table per threshold |
| 6 Camera calibration | RMS **0.415 px**, focal length recovered to 0.29%. RMS stays flat 3→15 views while focal error moves 3× — RMS measures self-consistency, not accuracy |
| 10 CIFAR-10 from scratch | CNN **69.5%** vs MLP **39.5%**, with the MLP holding 7.7x the parameters |
| 11 Transfer on flowers | frozen MobileNetV2 **88.5%** vs **43.5%** from scratch, in a small fraction of the training time |
| 12 Lucas–Kanade | 0.22 px endpoint error; the pyramid is worth nothing below ~10 px/step and everything above it |
| 12b Background subtraction | KNN best overall IoU (0.76) but loses a parked object entirely; slow running average scores 0.69 and keeps 94% of it |
| 13 Segmentation IoU/Dice | clean: k-means 0.980 > GrabCut 0.971 > Otsu 0.914 > watershed 0.803 > adaptive 0.446. Under shadow only GrabCut holds (0.982); everything else falls below 0.25 |

---

## Still left

### A1. Edit the "What I learned" paragraphs — only you can do this
Five paragraphs, in `README.md` and the four `projects/*/README.md`, each marked with an HTML comment. They
have been rewritten around the new measurements, so the facts are current — but the voice is not yours.
Rewrite them. Keep the numbers; change anything that is not true for you.

### A2. Deploy the Hugging Face Space

> **Update, 2026-12-16:** these steps were run through the deploy workflow and failed. Hugging Face now
> requires a PRO plan to host Gradio Spaces on its free CPU tier; Static Spaces are still free. The steps below
> only work with a PRO account or after switching to a Static Space or another host.
1. Account at https://huggingface.co/join, then a **write** token at https://huggingface.co/settings/tokens.
2. `pip install huggingface_hub`
3. `HF_TOKEN=hf_xxx python scripts/deploy_space.py <your-hf-username>/egypt-vision-lab`
   (PowerShell: `$env:HF_TOKEN="hf_xxx"; python scripts/deploy_space.py <user>/egypt-vision-lab`)
4. Open the printed URL, wait for the build, click through a few tabs, put the link at the top of `README.md`.

The upload was attempted on 2026-12-16 and stopped at Hugging Face's PRO-plan check (see the note above).

### A3. LinkedIn post
Use a GIF from `assets/`. Draft:

> Finished my computer vision capstone: 18 projects and 10 labs in one repo, with an AI-agent interface
> (MCP) and CI that re-measures every result on each push. Two things I did not expect: swapping hand-made
> features for a frozen ImageNet backbone took my leaf-disease classifier from 70% to 85%, and the *same*
> swap made my deepfake detector slightly worse — ImageNet features are trained to ignore exactly the
> artefacts a face swap leaves behind. Code: github.com/Forzanmo/cv-project-port

### A4. Check the assessment wording
The portfolio guide describes four milestones made of **lab work**; the catalog describes 18 **capstone
projects**. This repo now holds both — `projects/` for the briefs, `labs/` for the guide's lab items — so
this is no longer a risk to the grade either way. Still worth confirming with the TA (Eng. Youmna Ahmed)
which one is being marked, so you know which to lead with in the demo.

### Part B. Real photos and clips — still entirely open
Every Tier 1 and 2 brief says "self-captured", and all of them still run only on generated scenes. The
capture table from the previous handoff is unchanged and still applies; the one thing that has changed is
that more of the code paths you would point at those photos have now been exercised. Two additions:

- **Project 7** now takes `calibration=calibration.npz`, so calibrate before defining the bay ROIs.
- **Project 16** takes `calibration=`, `camera_height_m=` and `camera_pitch_deg=`; without them its speed
  figure is from an assumed scale and says so.
- **Project 11** takes `phone_jpeg=` for a real RAW+JPEG pair, which is the only way its stretch goal
  becomes a genuine comparison.
- **Project 17** takes a crowd clip at `data/crowd.mp4` for the rate-of-increase goal.

**Camera calibration** (`scripts/calibrate_camera.py`) is now validated end to end by lab 6 against a known
camera, so the script itself is not in doubt — it just needs your printed checkerboard. Print
https://docs.opencv.org/4.x/pattern.png, 10–20 photos from different angles with the whole board visible:

```bash
python scripts/calibrate_camera.py photos/checkerboard --cols <inner corners across> \
  --rows <inner corners down> --square-mm <printed square size> --out calibration.npz
```

Quote the RMS it prints in the Milestone 2 README — and quote lab 6's finding next to it, that RMS alone
does not tell you the calibration is accurate.

### Remaining code gaps (small)
- **Project 15 is still near chance (53.6%)** and a frozen backbone did not help. The next real step is
  fine-tuning, or features built for compression/blending artefacts — not a bigger general-purpose
  backbone. Say this in the README rather than hiding it; it is a better answer than a number.
- **Project 16's per-class accuracy is still ~70%** — MOG2 merges adjacent vehicles into one blob. Counting
  is right; classification is not.
- **Project 14 has no self-captured samples** and composes word images from real letters rather than using
  real handwritten words.
- **Project 13 reports class indices, not names** — the downsampled PlantVillage export does not store them.
  The full dataset (`plantvillage_deeplearning_paper_dataset.7z`) has named folders if you want real names.
- **Four repos vs one monorepo.** The guide asks for four milestone repositories; this is one with four
  folders. Splitting it would duplicate `cvkit/` four times, so it is a deliberate choice — but say so in
  the demo rather than letting a marker notice it.

## Final checks before you submit

1. `pytest` passes and CI is green: https://github.com/Forzanmo/cv-project-port/actions
2. Every README number was produced by a run you can point to (`reports/SCOREBOARD.md`,
   `reports/REAL_DATA_RESULTS.md`, `reports/LABS.md`).
3. No secrets and no personal photos (`git status`, `git ls-files | head -100`). `data/` is git-ignored —
   keep it that way; the datasets in it are 850 MB.
4. Re-read [`COMPLIANCE.md`](../COMPLIANCE.md), update anything you changed, and keep the remaining "Partly"
   rows visible. An examiner respects an honest gap more than an overstated claim.

## Source documents
- `CSE381 Capstone Portfolio Project Catalog` — the 18 briefs
- `CSE381 Student Portfolio and GitHub Guide` — the repository checklist, README template, four milestones
