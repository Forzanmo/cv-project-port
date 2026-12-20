# Milestone 1: Classical Vision Toolkit

![Synthetic milestone demo](../../assets/p03_panorama_stitcher.gif)

*Illustration from a synthetic smoke-test scene, not the accompanying real-data result.*

[All milestones](../../README.md) · [Portfolio readiness](../../docs/internal/PORTFOLIO_READINESS.md)

## Result

Document scanner: page corners within 3.2 px on all 6 synthetic scenes (mean 1.9 px) · Bubble grader: 100% mark-reading accuracy on the sheets it locates (synthetic)

## How to run

```bash
git clone https://github.com/Forzanmo/cv-project-port
cd cv-project-port
pip install -r requirements.txt
python -c "from cvkit import registry; [print(i, registry.get(i).run().summary) for i in (1, 2, 3, 4, 5, 6,)]"
python app.py    # the same projects, one tab each
```

Projects 1–6. Each module's docstring states the pipeline from the course brief and which stretch goal it implements.
Run any of them with `python -c "from cvkit import registry; print(registry.get(<id>).run().summary)"`, through
`python app.py`, or through the MCP server. Results live in [`reports/SCOREBOARD.md`](../../reports/SCOREBOARD.md).

The guide's lab work for this milestone — filtering and pyramids, the Canny+Hough lane lab, the from-scratch Harris
detector and the SIFT/ORB ratio-test ablation — is in [`labs/m1_classical_toolkit/`](../../labs/m1_classical_toolkit),
with results in [`reports/LABS.md`](../../reports/LABS.md).

| # | Project | Key result (synthetic scenes) |
|---|---|---|
| 1 | Document scanner | page corners within ~1.4 px of ground truth; the Hough-intersection fallback is now within **3.2 px on all 6 scenes (mean 1.9 px)** |
| 2 | Lane detector | lane found in 100% of frames; departure warning implemented |
| 3 | Panorama stitcher | 4 shuffled images re-ordered and stitched automatically |
| 4 | Coin counter | all 7 coins found; value off by one denomination in the default scene (25 vs 50 piastres are only 2 mm apart) |
| 5 | Bubble grader | 100% mark-reading accuracy on sheets it locates; 1 of 12 sheets not located and flagged for review |
| 6 | Court lines | court corners within ~5.3 px; **two competing detectors**, the better chosen automatically; player position projected to metres |

## Project 2 on public footage (not self-captured)

The catalog allows public dashcam data for project 2, so it was run on two public clips from Udacity's
CarND-Advanced-Lane-Lines repository (MIT licence; sources and SHA-256 in
[DATASET_REGISTER.md](../../docs/DATASET_REGISTER.md); full output in
[PUBLIC_FOOTAGE_RESULTS.md](../../reports/PUBLIC_FOOTAGE_RESULTS.md)). These clips have no lane ground truth, so
the numbers below are a lane-found rate and the steadiness of the lane centre, not an accuracy.

| Public footage (not self-captured) | Frames | Lane found (this frame) | Centre jitter median / p95 |
|---|---|---|---|
| `project_video.mp4`, daytime highway | 1260 | 96.5% | 1.84 / 8.73 px |
| `challenge_video.mp4`, patched asphalt and an overpass | 484 | 72.3% | 2.5 / 24.33 px |

"Found" means the detector returned both lines in that frame, not that they are the right lines. By eye, on nine
frames of the two clips, the lines follow the markings near the car, but the region of interest starts at 45% of
the frame height, above these clips' horizon (about 57%), so the drawn lane crosses itself above the vanishing
point and the departure warning fires when the car is centred. The smoothed tracker shows a lane in 100% of frames
because it keeps the last lane through misses. Both clips are daytime: there is still no night clip.

## Project 1 — the Hough fallback, fixed

Taking only the single most extreme Hough line per side is what used to put this ~50 px out on two of six pages: one
spurious long line — a desk edge, a shadow boundary, a ruled line near the margin — becomes the extreme and the whole
quad follows it. It now builds several candidate quads, from several accumulator thresholds and from the two outermost
lines on each side, and scores each by how much of its own border actually lies on an edge pixel, with a small bonus for
enclosed area to break the near-ties (the competing candidate is almost always a *smaller* rectangle cutting across the
text block).

| | Before | After |
|---|---|---|
| Mean corner error over 6 pages | 18.6 px | **1.9 px** |
| Worst page | 57.2 px | **3.2 px** |

Known limit: project 1's adaptive threshold hollows out very thick solid bars (visible on the synthetic title bar).

## Project 6 — the court quad, two ways

The brief asks for the template match to be driven by detected lines. It now is. Two arms run every time:

- **hough** — the white line pixels only, with the four touchlines recovered as the intersections of the extreme Hough
  lines. Floor colour never enters it.
- **colour** — the largest convex quad of the colour-segmented playing surface. Simpler, but it assumes a warm floor.

Each candidate is scored by warping the detected line mask into template space and measuring how much line lands on the
template's own lines versus on bare floor — the template match used as a referee, not only as output — and the better
one drives the homography. `quad_source` in the metrics always says which won. On the default orange court the colour
arm wins narrowly (5.3 px against 6.0 px); **repaint the floor green and the colour arm fails outright while the Hough
arm still finds the court**, which is the failure the old version could not survive.

## What I learned

> **Pending owner review.** The guide asks for a short personal reflection, and only the repository's owner can
> write it. Until then, this section lists what the measured results show, not a personal account.

**Learning outcomes supported by the measured results**

The classical pipelines demonstrate the value of geometry, interpretable features and candidate scoring. Scoring Hough-based page-corner candidates reduced the reported worst-case synthetic corner error from 57.2 to 3.2 pixels. The SIFT/ORB ablation illustrates how match filtering affects correspondence precision. Real photographs remain necessary to establish robustness outside generated scenes.

## Built with

Python · OpenCV · NumPy · scikit-image. CSE381 Computer Vision, MSA University. MIT licence.
