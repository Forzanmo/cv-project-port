# Milestone 4: Motion & Segmentation Toolkit

![Synthetic milestone demo](../../assets/p17_crowd_density.gif)

*Illustration from a synthetic smoke-test scene, not the accompanying real-data result.*

[All milestones](../../README.md) · [Portfolio readiness](../../docs/internal/PORTFOLIO_READINESS.md)

## Result

Crowd count: MAE 30.8 with frozen-backbone cell features vs 68.5 baseline (real ShanghaiTech Part B) · Segmentation under shadow: GrabCut IoU 0.982 (Lab 13)

## How to run

```bash
git clone https://github.com/Forzanmo/cv-project-port
cd cv-project-port
pip install -r requirements.txt
python -c "from cvkit import registry; [print(i, registry.get(i).run().summary) for i in (16, 17,)]"
python app.py    # the same projects, one tab each
```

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

Runs on a synthetic junction. Per-vehicle class accuracy, which matches each counted vehicle to the nearest true one,
averages 85.8% over seeds 0-3 (100.0%, 83.3%, 60.0%, 100.0%; [`reports/P16_SEEDS.json`](../../reports/P16_SEEDS.json)).
It was 54.4% (57.1% at seed 0), with no car found on any seed: the classifier was trained on ground-truth boxes but
shown MOG2 boxes, which are shorter than the vehicle and split buses and trucks, so a detected car had a bus's aspect
ratio. It now trains on the detector's own boxes, each labelled by the true box it overlaps most; the training clips
(seeds 11-14) never overlap the scored ones. Counting is not perfect either: seeds 1 and 2 count 6 and 5 of 7.

Real input: `video=junction.mp4` reads the file (frames, fps and size are reported), and `crops_dir=` trains the
classifier on your own labelled crops (`crops/<car|bus|truck|motorcycle>/*.jpg`). With a real video there is no ground
truth, so counts are reported as unverified until you count the clip by hand.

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

> **Pending owner review.** The guide asks for a short personal reflection, and only the repository's owner can
> write it. Until then, this section lists what the measured results show, not a personal account.

**Learning outcomes supported by the measured results**

The motion and segmentation comparisons show that the preferred method depends on the objective: strong overall foreground IoU did not guarantee retention of a stationary object. GrabCut's synthetic shadow performance remained considerably stronger than the other tested segmentation methods. On ShanghaiTech Part B, learned cell features reduced crowd-count MAE from 68.51 to 30.76, while the rate-of-increase estimate still requires genuine temporal validation.

## Built with

Python · OpenCV · NumPy · scikit-learn. CSE381 Computer Vision, MSA University. MIT licence.
