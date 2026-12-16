# Milestone 1: Classical Vision Toolkit

Projects 1-6. Each module's docstring states the pipeline from the course brief and which stretch goal it implements. Run any of them with `python -c "from cvkit import registry; print(registry.get(<id>).run().summary)"`, through `python app.py`, or through the MCP server. Results live in [`reports/SCOREBOARD.md`](../../reports/SCOREBOARD.md).

| # | Project | Key result (synthetic scenes) |
|---|---|---|
| 1 | Document scanner | page corners within ~1.4 px of ground truth; Hough-intersection fallback implemented |
| 2 | Lane detector | lane found in 100% of frames; departure warning implemented |
| 3 | Panorama stitcher | 4 shuffled images re-ordered and stitched automatically |
| 4 | Coin counter | all 7 coins found; value off by one denomination in the default scene (25 vs 50 piastres are only 2 mm apart) |
| 5 | Bubble grader | 100% mark-reading accuracy on sheets it locates; 1 of 12 sheets not located and flagged for review |
| 6 | Court lines | court corners within ~5.5 px; player position projected to metres |

Known limit: project 1's adaptive threshold hollows out very thick solid bars (visible on the synthetic title bar).

## What I learned
<!-- Drafted from the build and the measured results; edit into your own voice. -->
The classical pipelines were the easy part to get running and the hardest to make trustworthy. The Hough-line fallback
for finding a page's corners looked fine until I measured it against known ground truth and found it was off by about
50 pixels on two of six test pages, while the contour method was within two pixels every time. Parameters that worked on
one image quietly failed on the next, which is why I stopped judging by eye and started scoring corner error, coin value
error and bubble-reading accuracy. The bubble grader taught me to treat "I could not read this sheet" as a result worth
reporting rather than a bug to hide: one of twelve sheets was not located and is flagged for review instead of being
graded wrongly. I also learned how little separates two coins by size alone: a 25 and a 50 piastre coin are about two
millimetres apart, so the colour check from the stretch goal is not a nicety, it is what makes the count right.
