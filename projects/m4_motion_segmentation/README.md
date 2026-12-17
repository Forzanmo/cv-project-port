# Milestone 4: Motion & Segmentation Toolkit

![Crowd density heat map (project 17)](../../assets/p17_crowd_density.gif)

Projects 16–17. Each module's docstring states the pipeline from the course brief and which stretch goal it implements.
Run any of them with `python -c "from cvkit import registry; print(registry.get(<id>).run().summary)"`, through
`python app.py`, or through the MCP server. Results live in [`reports/SCOREBOARD.md`](../../reports/SCOREBOARD.md) and
[`reports/REAL_DATA_RESULTS.md`](../../reports/REAL_DATA_RESULTS.md).

The guide's lab work for this milestone — Lucas–Kanade tracking, background subtraction, and the segmentation IoU/Dice
table — is in [`labs/m4_motion_segmentation/`](../../labs/m4_motion_segmentation), with results in
[`reports/LABS.md`](../../reports/LABS.md). The IoU table the guide asks to be kept in a README is reproduced below.

## Project 17 — crowd density on real data (ShanghaiTech Part B)

Three arms, because the brief asks for a classical baseline *and* a lightweight learned density model:

| Arm | What it is | MAE | RMSE |
|---|---|---|---|
| baseline | one global coefficient on mean edge density | 68.5 | 88.7 |
| handcrafted | ridge on seven hand-made statistics per grid cell | 65.6 | 86.0 |
| **learned** | ridge on frozen MobileNetV3 features per grid cell | **30.8** | — |

On 40 held-out scenes averaging 116 people. The backbone arm more than halves the error of the hand-made features,
which barely improved on the baseline at all — hand-made cell statistics cannot count heads, and that was the honest
limit of the previous version of this project.

The rate-of-increase stretch goal is still only **partly** done: with no real crowd video available (ShanghaiTech ships
stills), it measures the rate across scenes sorted by head count, and `rate_source` in the metrics says so. Drop any
elevated-view clip at `data/crowd.mp4` and it switches to consecutive frames.

## Project 16 — vehicle counter

Runs on a synthetic junction: it counts correctly but classifies poorly (~70% per class), because MOG2 merges adjacent
vehicles into one blob and the classifier then sees two cars as one truck. Correct totals and correct classes are
separate problems, and only the first is solved.

The speed estimate is now derived from the camera, not assumed. Pass `calibration=calibration.npz` (from
`scripts/calibrate_camera.py`) with the mounting height and tilt, and the metres-per-pixel scale comes from the focal
length; `scale_source` in the metrics says which was used. It matters: on the synthetic clip the previously assumed
0.06 m/px turned out to be about four times too large, which had the mean speed at 27 km/h instead of 6 km/h.

## Segmentation methods by IoU (Lab 13)

Five methods on scenes with exact ground-truth masks, repeated under the repo's degradation conditions. Mean IoU over
8 scenes:

| Method | Clean | Harsh sun | Shadow | Night |
|---|---|---|---|---|
| Otsu | 0.914 | 0.482 | 0.136 | 0.485 |
| Adaptive threshold | 0.446 | 0.255 | 0.248 | 0.090 |
| k-means on colour | **0.979** | 0.503 | 0.140 | 0.620 |
| GrabCut | 0.971 | **0.817** | **0.982** | **0.913** |
| Watershed | 0.803 | 0.411 | 0.117 | 0.511 |

k-means wins on clean scenes by a nose (Dice 0.989 against GrabCut's 0.985), but GrabCut is the only method that
survives bad light — every other method falls below 0.25 under shadow. Dice scores and the full table are in
[`reports/LABS.md`](../../reports/LABS.md).

`cv2.kmeans` seeds its initial centres from OpenCV's *global* RNG, so that row used to move between runs and once
swapped the top two places. The RNG is now pinned in `segment()`: three consecutive runs give identical numbers. A
ranking that changes when you re-run it is not a ranking.

## What I learned
<!-- Drafted from the build and the measured results; edit into your own voice. -->
Motion is where a method's assumptions show up fastest. Background subtraction counted every vehicle correctly on my
synthetic junction, but when two vehicles drove close together it merged them into one blob and the classifier then
mislabelled cars as trucks, so correct totals and correct classes turned out to be separate problems. I tried to fix it
by slowing the background model and widening the morphological close, and it got worse, which was a useful reminder to
keep the version that worked and write down the limit rather than keep tuning. The background-subtraction lab then
taught me the sharper version of the same lesson: KNN has the best overall foreground IoU of the four methods I
compared, but it has completely lost an object that parks and stays parked, while a slow running average scores worse
overall and keeps 94% of it. "Which subtractor is best" has no answer until you say best at what. The crowd estimator
was the clearest measurement of all: my hand-made cell features barely improved on an edge-density baseline (65.6
against 68.5 mean absolute error on crowds of about 116), and swapping them for a frozen CNN's features cut the error to
31. Finally, the speed estimate in the vehicle counter was quietly wrong the whole time — the 0.06 metres per pixel I
had assumed was about four times too large, and I only found that out once I derived the scale from a real calibration.
