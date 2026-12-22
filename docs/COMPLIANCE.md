# Compliance check against the two course documents

> Portfolio preparation update: see [PORTFOLIO_READINESS.md](internal/PORTFOLIO_READINESS.md) for the current owner decisions, exact candidate ML pins, evidence-based reflections, security scan and private staging workflow. Historical tables below are preserved as dated observations and do not prove present deployment or approval.

Checked against `CSE381 Capstone Portfolio Project Catalog` and `CSE381 Student Portfolio and GitHub Guide`.
Status: **Met**, **Partly**, **Not met**. "Synthetic" means it works, but only on generated scenes.

## Review of 2026-12-16 17:16 UTC (checked against the repo, not against claims)

> **Superseded by the commit that carries this note.** The review below was correct when it was written: the work it
> looked for was on another machine and unpushed, which is exactly the possibility it flags. Four of its seven rows are
> answered by this commit — the torch backbone, MedMNIST on real data, the lab milestones it does not list, and CI. The
> three that remain open are the three only the repo's owner can close: the Hugging Face Space, the "what I learned"
> paragraphs in their own voice, and the LinkedIn post. The row-by-row answer is directly beneath the table. It is kept
> rather than deleted because a dated audit that was accurate on its date is worth more than a tidy document.

The latest commit on `main` is the CI bot's scoreboard commit (12:54 UTC) on top of the last code commit (12:48).
No commit, branch, pull request or fork from the owner exists after that. Anything done since then is either on another
machine and unpushed, or not done. What was verified:

| Item from `HANDOFF.md` | Verified state |
|---|---|
| CI green on the latest code commit | **Yes.** Run for `1163862` completed with success. |
| Torch backbone actually ran | **Not evidenced.** No result anywhere in the repo names `mobilenetv3_small_100 (frozen, ImageNet)`; every committed "learned" result still says classical features. |
| Real photos and clips in | **Not evidenced.** No new files outside `assets/p??_*`, the only new asset is the blank bubble sheet; no real-photo result is recorded anywhere. |
| MedMNIST ran on real data | **Not evidenced.** `reports/REAL_DATA_RESULTS.md` contains no project 18 entry. |
| Hugging Face Space deployed | **Not found.** Hugging Face's public search returns no Space named `egypt-vision-lab`, and the README has no Space link. A private Space or a different name would not show up. |
| README "what I learned" in the owner's voice | **No.** All five paragraphs are still the drafted text with the "Drafted from the build" marker. |
| LinkedIn post | Nothing in the repo (it would not be, but nothing records it). |

Statuses in the tables below are therefore unchanged from the earlier check.

### Answer to that review, as of this commit

| Item | State now | Evidence in this commit |
|---|---|---|
| CI green on the latest code commit | Still yes; this commit adds the labs to the CI job | `.github/workflows/run-all.yml` |
| Torch backbone actually ran | **Done.** Every Tier-3 real-data result names `mobilenetv3_small_100 (frozen, ImageNet)` | [`reports/REAL_DATA_RESULTS.md`](../reports/REAL_DATA_RESULTS.md); project 13 went 69.7% -> 85.3%, project 17's MAE 65.6 -> 30.8 |
| MedMNIST ran on real data | **Done.** Project 18 now has an entry, on real RetinaMNIST with all five severity grades | `REAL_DATA_RESULTS.md`, `by_severity` |
| The guide's lab milestones (not in the review's list, and the largest gap in this document) | **Done.** Ten labs, generated report, 16 tests, in CI | [`labs/`](../labs), [`reports/LABS.md`](../reports/LABS.md) |
| Real photos and clips in | **Still not done.** Unchanged: every Tier 1 and 2 brief still runs on generated scenes only | — |
| Hugging Face Space deployed | **Still not done.** The deploy workflow ran on 2026-12-16 and failed: Hugging Face requires a PRO plan for Gradio Spaces on free CPU | `.github/workflows/deploy-space.yml` run log |
| README "what I learned" in the owner's voice | **Still not done.** The paragraphs were rewritten around the new measurements, so the facts are current, but the marker and the voice are not the owner's | all five still carry the "Drafted from the build" marker |
| LinkedIn post | **Still not done.** A draft is in `HANDOFF.md` | — |

## Cross-cutting gaps (apply to many projects)

1. **No self-captured data.** Tier 1 and 2 briefs say "self-captured photos/clips". Everything there runs on synthetic
   scenes. Real data is used only for projects 13, 14, 15 and 17.
2. ~~No transfer-learned CNN anywhere.~~ **Done.** Every Tier-3 result in
   [`reports/REAL_DATA_RESULTS.md`](../reports/REAL_DATA_RESULTS.md) now comes from a frozen ImageNet MobileNetV3
   (`CVKIT_BACKBONE=torch`, timm), and each metric names the backbone that produced it. Set
   `CVKIT_BACKBONE_STRICT=1` and a broken torch install raises instead of silently reverting to classical features --
   the silent fallback was how this gap stayed invisible.
3. **No calibration from *your* camera.** Lab 6 (`labs/m2_camera_pipeline/lab06_camera_calibration.py`) now runs
   Zhang calibration end to end and validates it against a known camera (focal length recovered to within 0.3%, RMS
   0.42 px), and projects 7, 12 and 16 accept a `calibration.npz` and use it -- project 16 derives its speed scale from
   the focal length instead of an assumed 0.06 m/px. What is still missing is a calibration of *your own phone*, which
   needs a printed checkerboard: run `scripts/calibrate_camera.py` on your shots.
4. **Deployment: browser demo live** at https://static-publish.vercel.app since 21 December 2026. The full Gradio app is not hosted (Hugging Face asks for a PRO plan). LinkedIn post: not written.

## Catalog: the 18 briefs

| # | Pipeline | Data | Stretch goal | Notes |
|---|---|---|---|---|
| 1 Document scanner | Met | Synthetic | Met | Hough-corner fallback now within 3.2 px on all 6 scenes (mean 1.9 px; was ~50 px off on 2 of 6). Candidate quads are scored by edge support rather than taking the single most extreme line. Batch-to-PDF implemented and tested on 3 images. |
| 2 Lane detector | Met | Public dashcam clips (allowed by the brief) | Partly | Both lines found in 96.5% and 72.3% of frames of two daytime clips (`reports/PUBLIC_FOOTAGE_RESULTS.md`); no ground truth. Day/night robustness measured on synthetic frames only. |
| 3 Panorama | Met | Synthetic | Met | Feather blend, 3+ images, automatic ordering recovered on shuffled synthetic views. |
| 4 Coin counter | Met | Synthetic | Met | Colour tie-break fixes the 25/50 piastre confusion; it fails to find the reference card under several degraded conditions. |
| 5 Bubble grader | Met | Synthetic | Met | Item facility and ambiguous-mark flagging done. 1 of 12 synthetic sheets not located. |
| 6 Court lines | Met | Synthetic | Met | Two arms now compete: Hough-line intersection of the white court lines, and the colour-segmented floor. Each candidate is scored by warping the detected lines into template space and measuring the match, and the better one drives the homography (`quad_source` says which). On a repainted green court the colour arm fails outright and the Hough arm still finds the court. |
| 7 Parking | Met | **Real** (public aerial car parks, allowed by the brief) | Met | Edge density **and** MOG2, both measured every run, with per-cue accuracy reported (`accuracy_pct_by_cue`); fusing them beats edge alone (96.7% to 98.3% on seed 2). Takes a `calibration.npz` and undistorts every frame before the bay ROIs are read. Occupancy chart produced. |
| 8 Produce sizer | Met | Synthetic | Met | Reference card validated by its ID-1 aspect ratio and rectangularity (a partly hidden or wrong object is refused with a reason), fruit outline back-projected to millimetres through the card homography, optional `calibration=` undistorts first (17 Dec 2026). Within about 2% on synthetic scenes. Ripeness is a single hue rule. Under harsh sun, night and shadow it now refuses to measure instead of returning errors of up to 8000%. No real photo measured yet. |
| 9 ID rectifier | Met | Synthetic | Met | OCR run and recorded in `reports/ocr_results.json` (Tesseract 5.3.4, 3 synthetic cards per condition): the correction stage is neutral on a clean card (100% to 99.5%) and lowers shadow (34.9% to 22.0%) and night (86.9% to 31.6%). An earlier easyocr run that showed a gain under shadow left no results file and is not counted. No real ID photo scored. |
| 10 HDR | Met | Synthetic | Met | Bracket is synthesised from one image, not real exposures; gamma assumed 2.2, not recovered. Ghost removal runs but is checked only on a simulated moving blob. |
| 11 ISP demo | Met | Simulated Bayer (allowed by the brief) | Partly | Every tab of the app now has a stage slider over `Result.frames` (the ISP's 5 stages), with the all-at-once gallery moved into a collapsed panel. The comparison takes a `phone_jpeg=` argument for a real side-by-side; with only one file supplied, `comparison_reference` says plainly that the number is round-trip loss through our own pipeline, not a comparison against a phone ISP. Still **Partly** because no real RAW+JPEG pair has been run. Since 17 Dec 2026 it also accepts real RAW (`raw=` a `.npy` mosaic, or a camera RAW with rawpy) and the RGGB demosaic code is fixed (it swapped red and blue). No real RAW and phone JPEG pair has been run, so the stretch stays Partly. |
| 12 AR guide | Partly | Synthetic | Met | ArUco + solvePnP + overlay + multi-marker content done. Accepts a real `calibration.npz`; with none it uses assumed intrinsics and says so. |
| 13 Leaf disease | Met | **Real** (32x32, 38 classes) | Not met | Classical kNN baseline 41.1% -> frozen MobileNetV3 + linear head **85.3%** (the committed classical baseline is the kNN 41.1%; no committed run records a classical linear head). No Hugging Face Space yet. Class names are not stored in the downsampled export; pass `class_names_file=` to name them. `save_model=` writes the trained head and `model=` + `image=` classifies a new photo without retraining (17 Dec 2026). |
| 14 Arabic OCR | Partly | **Real** (AHCD) | Met | The pipeline on 1,000 real handwritten words: 0.1% word accuracy, 87.4% character error rate (`reports/P14_HANDWRITING.json`). Binarise, connected components, classifier, word reader done: 87.1% per letter; on 200 words composed from isolated test-split letters 47.5% (random strings) and 49.5% (real spellings), 83.5% with a closed-vocabulary lexicon holding every test word (GitHub Actions run 51115954553). Word scores were 20.0%, 21.5% and 75.0% until letters cut from words were trimmed like the training letters (22 Dec 2026). A separate word reader trained on real joined handwriting reads 57.0% of unseen words (`reports/P14_WORD_READER.json`). Still Partly: the brief's own letter-cutting pipeline cannot read joined writing, and there are no self-captured samples. |
| 15 Deepfake | Partly | **Real** (Yonsei set, not FF++) | Met | A Haar frontal-face detection/crop stage now runs before the classifier and reports its hit rate. The result stays near chance even with the pretrained backbone -- see the note below, which is the honest finding. Video vote still uses groups of frames, not real videos. Occlusion map exists. Since 22 Dec 2026 an experiment that controls for JPEG settings reaches 60.0% balanced accuracy, ROC-AUC 0.642 (`reports/P15_ARTEFACTS.json`): above chance, still weak. |
| 16 Vehicle counter | Partly | Public clip (car park, not a junction) | Partly | MOG2, morphology, tracking, line-crossing, tallies done. On the public clip 12 counted vs 4 true (`reports/PUBLIC_FOOTAGE_RESULTS.md`); a comparison tracker in `cvkit/tracking.py` counted 7 (`reports/P16_PUBLIC_CLIP_TRACKERS.json`); choosing the tracker by scene cut the held-out synthetic count error from 62 to 43 (`reports/P16_SCENE_SELECTION.json`). Per-vehicle class accuracy on the synthetic junction averages 85.8% over seeds 0-3 (`reports/P16_SEEDS.json`). Still Partly: no junction footage, no labelled real crops, so real class accuracy is unknown. Speed uses an assumed scale unless a calibration file is given. |
| 17 Crowd density | Met | **Real** (ShanghaiTech B) | Partly | Three arms now: global edge density, ridge on hand-made cell statistics, and ridge on frozen-backbone features per cell -- the brief's "lightweight CNN density-regression approach". The backbone arm roughly halves the error. Rate-of-increase reads a real video from `data/crowd.mp4` when one is supplied and `rate_source` says which it used; with none it still falls back to scenes ordered by count, so the stretch goal stays **Partly**. |
| 18 Medical | Met | **Real** (RetinaMNIST) | Met | Now run on real data: RetinaMNIST downloaded from Zenodo, all five diabetic-retinopathy severity grades, with the frozen MobileNetV3 backbone. Confusion matrix, precision/recall, occlusion map and imbalance reporting all on real images. Since 22 Dec 2026 a head tuned on training data only catches 90.7% of abnormal cases (was 53.6%) at 65.1% specificity. |

## Portfolio guide

| Requirement | Status | Notes |
|---|---|---|
| README: what and why | Met | Top-level README; short per-milestone READMEs. |
| README: screenshot or GIF | Met | A demo GIF heads the top-level README and each milestone README. |
| README: how to run, tested from a clean clone | Met | Four commands in the top-level README. CI installs from a clean checkout and runs the tests on every push; it does not launch `python app.py`. |
| README: key result in one line | Met | A one-line `## Result` under the top-level demo GIF; per-milestone tables give the rest. |
| README: "what I learned" | Met | All five READMEs open the section with the owner's own reflection. |
| requirements.txt with exact versions | Met | Pinned; torch/timm left unpinned in the optional file. |
| .gitignore (datasets, caches, checkpoints, large media) | Met | |
| Code in at least 2 files | Met | |
| LICENSE (MIT) | Met | |
| No keys or personal data | Met | `kaggle.json` and `.env` are git-ignored. |
| Four milestone repositories | Partly | One monorepo with four milestone folders instead of four repos. |
| Milestone contents from the labs (Harris from scratch, SIFT ablation, calibration lab, CIFAR-10 / MobileNetV2 flowers, Lucas-Kanade tracking, background subtraction, segmentation IoU table) | Met | Added as [`labs/`](../labs), grouped into the guide's four milestones, with results generated into [`reports/LABS.md`](../reports/LABS.md) and the light ones covered by `tests/test_labs.py` and run in CI. See the lab table below. |
| Milestone 3: Gradio demo on Hugging Face Spaces | Not met | `app.py` runs locally. The deploy workflow ran on 2026-12-16 and failed because Hugging Face requires a PRO plan for Gradio Spaces on free CPU; a Static Space or another host is needed. |
| Milestone 4: IoU results table kept in README | Met | Lab 13 compares Otsu, adaptive, k-means, GrabCut and watershed by IoU and Dice on scenes with exact ground truth, repeated under three degradations. Table in [`projects/m4_motion_segmentation/README.md`](../projects/m4_motion_segmentation/README.md) and [`reports/LABS.md`](../reports/LABS.md). |
| LinkedIn post with demo GIF | Not met | Not written. |

## The guide's lab milestones

Added in [`labs/`](../labs). Each lab is scored against a reference implementation or exact ground truth rather than
judged by eye, and `python -m labs.run_all` regenerates [`reports/LABS.md`](../reports/LABS.md). Labs 10 and 11 need
torch and ~520 MB of downloads, so CI runs the other eight and they are covered by `tests/test_labs.py`.

| Lab | Guide's item | Status | What it measured |
|---|---|---|---|
| 1 Filtering and pyramids | Labs 1-4: filtering, pyramids | Met | Hand-built separable Gaussian's kernel matches `cv2.getGaussianKernel` to 3e-17 and the blurred image to 1.2/255 (kernel truncation); 4-level Laplacian pyramid reconstructs losslessly. |
| 2 Canny + Hough lane lab | Labs 1-4: Canny+Hough lane detector | Met | Parameter study, not a second lane detector: Canny sigma and the Hough threshold are flat across their whole sweep (100% detection, 1.3-2.4 px centre error) while a misplaced ROI horizon drops detection to 75%. The ROI is the fragile stage. |
| 3 Harris from scratch | Labs 1-4: Harris-from-scratch | Met | With OpenCV's own box window the from-scratch response correlates **1.0000** with `cv2.cornerHarris`, which is what proves the structure-tensor maths; with the textbook Gaussian window, 0.777, and 86% of its corners land within 3 px of one of OpenCV's. |
| 4 SIFT/ORB ratio-test ablation | Labs 1-4: SIFT/ORB matching + ratio-test ablation | Met | Ratio swept 0.5-1.0 against a known homography: SIFT precision 23% with no test, 67-70% with it; ORB 16% to 69%. Full table of matches/precision/F1 per threshold. |
| 6 Camera calibration lab | Labs 5-9: phone camera calibration | Met | Checkerboard rendered through a **known** K: RMS 0.415 px and focal length recovered to 0.29%. The view-count sweep shows RMS flat (0.411-0.415) from 3 to 15 views while focal error moves 0.15-0.53% -- i.e. RMS does not tell you whether the calibration is accurate. |
| 10 CIFAR-10 CNN from scratch | Labs 10-11: CIFAR-10, CNN from scratch | Met | Conv net **69.5%** vs MLP **39.5%** *(rerun 17 Dec 2026 on GitHub Actions run 50014593871; CI skips this lab)* on 2000 held-out CIFAR-10 images, after 20 epochs on 20000, with the MLP holding 1,089,290 parameters to the CNN's 141,354. The MLP is the *larger* model, so the 30-point gap is attributable to weight sharing and locality rather than to capacity. Its training loss plateaus at 1.58 while the CNN's keeps falling to 0.55. |
| 11 MobileNetV2 transfer on flowers | Labs 10-11: MobileNetV2 transfer learning on flowers | Met | Frozen MobileNetV2 + linear head **88.5%** against **43.5%** *(rerun 17 Dec 2026 on GitHub Actions run 50014593871; CI skips this lab)* for the same small CNN trained from scratch, on 200 held-out Flowers-102 images across 20 classes (chance 5%). On the GitHub runner the transfer arm took 4.3 s of training against the from-scratch arm's 239.4 s, so it wins on a small fraction of the compute. |
| 12 Lucas-Kanade tracking | Labs 12-13: Lucas-Kanade tracking | Met | Tracked against known warps: 0.22 px median endpoint error. The pyramid buys nothing below ~10 px per step and everything above it (level 0 error 20 px vs level 3's 0.00 px at a 10 px step, window 21 px). |
| 12b Background subtraction | Labs 12-13: background subtraction | Met | MOG2, KNN, frame differencing and a running average on a clip with known masks and one object that parks. KNN wins overall IoU (0.76) but has lost the parked object entirely by the last frame; the slow running average scores 0.69 overall yet keeps 94% of it. The ranking depends on which question you ask. |
| 13 Segmentation IoU/Dice table | Labs 12-13: segmentation methods evaluated by IoU/Dice | Met | Five methods, exact ground-truth masks, four lighting conditions. Clean: k-means 0.979, GrabCut 0.971, Otsu 0.914, watershed 0.803, adaptive 0.446. Under shadow only GrabCut holds (0.982) while the rest fall below 0.25. `cv2.kmeans` seeds from OpenCV's global RNG, so that row moved between runs and once swapped the top two places; the RNG is now pinned and three consecutive runs are identical. |

Labs 5, 7, 8 and 9 of the syllabus (panorama stitching and the mini-ISP) are not duplicated: they are the substance of
capstone projects 3, 10 and 11.
