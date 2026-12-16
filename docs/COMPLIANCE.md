# Compliance check against the two course documents

Checked against `CSE381 Capstone Portfolio Project Catalog` and `CSE381 Student Portfolio and GitHub Guide`.
Status: **Met**, **Partly**, **Not met**. "Synthetic" means it works, but only on generated scenes.

## Review of 2026-12-16 17:16 UTC (checked against the repo, not against claims)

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

## Cross-cutting gaps (apply to many projects)

1. **No self-captured data.** Tier 1 and 2 briefs say "self-captured photos/clips". Everything there runs on synthetic
   scenes. Real data is used only for projects 13, 14, 15 and 17.
2. **No transfer-learned CNN anywhere.** Tier 3 briefs (13-16, 18) ask for a frozen pretrained backbone plus a new head.
   The code path exists (`CVKIT_BACKBONE=torch`, timm MobileNetV3) but was never run, because the sandbox cannot download
   weights. Every "learned" result so far uses classical colour+LBP+HOG features with a linear head.
3. **No real camera calibration.** Projects 8 and 12 use a reference card / assumed intrinsics. `cvkit.geometry` has a
   checkerboard calibration function that no project calls.
4. **Deployment not done.** The app is Space-ready (`space/`, `scripts/deploy_space.py`, layout verified to build) but the upload itself needs your Hugging Face token and was not run. LinkedIn post: not written.

## Catalog: the 18 briefs

| # | Pipeline | Data | Stretch goal | Notes |
|---|---|---|---|---|
| 1 Document scanner | Met | Synthetic | Met | Hough-corner fallback is within 2 px on 4 of 6 scenes, ~50 px off on 2. Batch-to-PDF implemented and tested on 3 images. |
| 2 Lane detector | Met | Synthetic | Met | Straight synthetic lanes only; real dashcam video path exists but is untested. Day/night robustness measured on synthetic frames. |
| 3 Panorama | Met | Synthetic | Met | Feather blend, 3+ images, automatic ordering recovered on shuffled synthetic views. |
| 4 Coin counter | Met | Synthetic | Met | Colour tie-break fixes the 25/50 piastre confusion; it fails to find the reference card under several degraded conditions. |
| 5 Bubble grader | Met | Synthetic | Met | Item facility and ambiguous-mark flagging done. 1 of 12 synthetic sheets not located. |
| 6 Court lines | Partly | Synthetic | Met | Court found by colour segmentation of the floor, then homography to a template. Hough lines are detected but not what drives the template match. Works only on an orange floor. |
| 7 Parking | Partly | Synthetic | Met | Edge density per bay only; MOG2 not used (the brief allows either). No camera calibration step. Occupancy chart produced. |
| 8 Produce sizer | Partly | Synthetic | Met | Reference-card scale and GrabCut done; no camera calibration. Ripeness is a single hue rule. Gives no result under most degraded conditions. |
| 9 ID rectifier | Met | Synthetic | Not met | Homography + white balance + CLAHE done. The OCR stretch goal is wired but was never run (no Tesseract/EasyOCR installed), so no character-accuracy number exists. |
| 10 HDR | Met | Synthetic | Met | Bracket is synthesised from one image, not real exposures; gamma assumed 2.2, not recovered. Ghost removal runs but is checked only on a simulated moving blob. |
| 11 ISP demo | Partly | Synthetic | Partly | Stages and Gradio app exist, but the app shows all stages in a gallery, not a slider that steps through them. Comparison is against the source image, not a phone JPEG. |
| 12 AR guide | Partly | Synthetic | Met | ArUco + solvePnP + overlay + multi-marker content done, with assumed intrinsics instead of calibration. |
| 13 Leaf disease | Partly | **Real** (32x32, 38 classes) | Not met | Classical baseline then "learned" head done: 41% to 70%. The learned arm is not a pretrained CNN. No Hugging Face Space. Class names unknown in the export. |
| 14 Arabic OCR | Partly | **Real** (AHCD) | Met | Binarise, connected components, classifier, word reader done: 86% per letter, 22% per word. No pretrained CNN; word images are composed from real letters, not real handwritten words. No self-captured samples. |
| 15 Deepfake | Partly | **Real** (Yonsei set, not FF++) | Met | Real result is near chance (58%). No face detection step (images are pre-cropped). Video vote uses groups of frames, not real videos. No pretrained CNN. Occlusion map exists. |
| 16 Vehicle counter | Partly | Synthetic | Partly | MOG2, morphology, line-crossing, tallies done; counting right, per-class accuracy ~70% (cars mislabelled). No pretrained CNN. Speed uses an arbitrary scale, not calibration. |
| 17 Crowd density | Partly | **Real** (ShanghaiTech B) | Partly | Baseline, regression, heat map, safe/caution/overcrowded done. The brief's "lightweight CNN" is not done; MAE ~66 on crowds of ~116 is a weak result. Rate-of-increase runs on ordered still scenes, not video. |
| 18 Medical | Partly | Synthetic (**real untested**) | Partly | Confusion matrix, precision/recall, occlusion, imbalance reporting done. Severity stretch goal implemented: uses RetinaMNIST's 5 grades when the data is present and a graded synthetic stand-in otherwise. **Never run on real data** because MedMNIST's host (Zenodo) is blocked in the sandbox; run it once on your machine. No pretrained CNN. |

## Portfolio guide

| Requirement | Status | Notes |
|---|---|---|
| README: what and why | Met | Top-level README; short per-milestone READMEs. |
| README: screenshot or GIF | Met | Figures in `assets/`; only one is embedded in the top-level README, the GIFs are not embedded anywhere yet. |
| README: how to run, tested from a clean clone | Met | CI installs and runs from a clean checkout on every push. |
| README: key result in one line | Partly | Per-milestone tables give results; not every project has a one-line headline. |
| README: "what I learned" | Met | Drafted for you; edit into your voice. |
| requirements.txt with exact versions | Met | Pinned; torch/timm left unpinned in the optional file. |
| .gitignore (datasets, caches, checkpoints, large media) | Met | |
| Code in at least 2 files | Met | |
| LICENSE (MIT) | Met | |
| No keys or personal data | Met | `kaggle.json` and `.env` are git-ignored. |
| Four milestone repositories | Partly | One monorepo with four milestone folders instead of four repos. |
| Milestone contents from the labs (Harris from scratch, SIFT ablation, calibration lab, CIFAR-10 / MobileNetV2 flowers, Lucas-Kanade tracking, segmentation IoU table) | **Not met** | The guide's milestones repackage *lab* work; this repo holds the *capstone* projects. None of those lab items are in it. |
| Milestone 3: Gradio demo on Hugging Face Spaces | Partly | `app.py` runs locally and the Space bundle is prepared; the deploy script is untested because Hugging Face is blocked in the sandbox. |
| Milestone 4: IoU results table kept in README | Partly | `cvkit.metrics` has IoU/Dice; no segmentation-method comparison table exists. |
| LinkedIn post with demo GIF | Not met | Not written. |
