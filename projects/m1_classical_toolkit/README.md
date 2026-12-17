# Milestone 1: Classical Vision Toolkit

![Panorama stitcher (project 3)](../../assets/p03_panorama_stitcher.gif)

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
<!-- Drafted from the build and the measured results; edit into your own voice. -->
The classical pipelines were the easy part to get running and the hardest to make trustworthy. The Hough-line fallback
for finding a page's corners looked fine until I measured it against known ground truth and found it was off by about
50 pixels on two of six test pages, while the contour method was within two pixels every time. What fixed it was not
better tuning but a different question: instead of trusting the most extreme line, generate several candidate quads and
score each one by how much of its border actually sits on an edge — which brought the worst page from 57 px to 3 px. The
court detector taught me the same thing from the other direction. Its colour-segmentation shortcut was more accurate
than the Hough-line version on the court I generated, so for a while I kept only the shortcut; then I repainted the
floor green and it found nothing at all, while the version I had nearly deleted still worked. Now both run and a score
decides. Parameters that worked on one image quietly failing on the next is why I stopped judging by eye and started
scoring corner error, coin value error and bubble-reading accuracy. The bubble grader also taught me to treat "I could
not read this sheet" as a result worth reporting rather than a bug to hide: one of twelve sheets is flagged for review
instead of being graded wrongly. And I learned how little separates two coins by size alone — a 25 and a 50 piastre coin
are about two millimetres apart, so the colour check from the stretch goal is not a nicety, it is what makes the count
right.
