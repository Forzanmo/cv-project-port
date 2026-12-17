# Milestone 2: Camera & Image Pipeline Suite

![ISP demo, stage by stage (project 11)](../../assets/p11_isp_demo.gif)

Projects 7–12. Each module's docstring states the pipeline from the course brief and which stretch goal it implements.
Run any of them with `python -c "from cvkit import registry; print(registry.get(<id>).run().summary)"`, through
`python app.py`, or through the MCP server. Results live in [`reports/SCOREBOARD.md`](../../reports/SCOREBOARD.md).

The guide's camera-calibration lab for this milestone is in
[`labs/m2_camera_pipeline/`](../../labs/m2_camera_pipeline), with results in
[`reports/LABS.md`](../../reports/LABS.md). Panorama stitching and the mini-ISP are not duplicated there — they are
projects 3 and 11.

| # | Project | Key result (synthetic scenes) |
|---|---|---|
| 7 | Parking occupancy | ~98–99% per-bay accuracy, from **two cues** (edge density + MOG2), each measured separately |
| 8 | Produce sizer | ~1% diameter error against a reference card |
| 9 | ID rectifier | **OCR character accuracy 98.6% → 99.3% clean, 90.2% → 91.0% under shadow** with the correction stage on |
| 10 | HDR fusion | clipped pixels fall from ~6.7% to ~0.2% |
| 11 | ISP demo | 5 stages, now behind a **slider** in the app; SSIM 0.91 vs reference, PSNR ~17.8 dB (see below) |
| 12 | AR guide | 100% marker detection, pose via solvePnP; takes a real `calibration.npz` |

## Calibration: RMS reprojection error 0.415 px

Lab 6 renders a checkerboard through a **known** camera and then calibrates from the renders, so it can report the error
in the quantity that matters rather than only RMS: focal length recovered to **0.29%**, principal point to 2.4 px, RMS
0.415 px over 15 views.

The view-count sweep is the part worth quoting. RMS barely moves between 3 and 15 views (0.411 → 0.415) while the focal
length error moves from 0.53% to 0.15%. **RMS does not tell you whether a calibration is accurate** — it measures how
well the fit explains its own corners. A calibration can hit 0.2 px RMS with the focal length 10% wrong.

Projects 7, 12 and 16 all accept a `calibration.npz` from `scripts/calibrate_camera.py`. Project 7 undistorts every
frame before the bay ROIs are read; project 16 derives its speed scale from the focal length.

## Project 7 — both cues, measured

The brief allows MOG2 *or* edge density. Both now run every time, and the metrics report each separately:

| Seed | Edge density | MOG2 | Fused |
|---|---|---|---|
| 0 | 99.17% | 94.58% | 99.17% |
| 1 | 97.50% | 90.42% | **98.75%** |
| 2 | 96.67% | 91.25% | **98.33%** |

MOG2 is the weaker cue on its own, because a car that was already parked when the clip started is background to it from
the first frame — but it catches arrivals and departures sharply, so the union of the two beats edge density alone. Lab
12b measures that weakness directly on a clip with one object that parks mid-way.

## Project 9 — the OCR stretch goal, finally run

This was the one stretch goal in the whole catalogue that had never been executed. It has now been, with easyocr on CPU
(`pip install --no-deps easyocr pyclipper python-bidi shapely ninja` — see `requirements-torch.txt` for why `--no-deps`):

| Condition | Character accuracy, correction off | Correction on |
|---|---|---|
| Clean | 98.6% | **99.3%** |
| Shadow | 90.2% | **91.0%** |
| Night | 93.8% | 92.4% |
| Harsh sun | card not located — no number | — |

So the white-balance + CLAHE stage helps under shadow and on a clean card, and **hurts at night**, and under harsh sun
the card is not found at all so there is nothing to read. An earlier 8.7% figure was a scoring bug, not an OCR failure:
the full OCR output was being compared against the card's title alone instead of against everything printed on it.

## Project 11 — the stage slider

The brief asks for "a slider to step through stages". Every tab of `app.py` now has one, over `Result.frames`, with the
all-at-once gallery moved into a collapsed panel beneath it. For the phone-JPEG comparison, pass `phone_jpeg=` with your
phone's own JPEG of the same shot; with only one file supplied, `comparison_reference` in the metrics says plainly that
the PSNR is round-trip loss through our own pipeline and **not** a comparison against a phone's ISP. The 17.8 dB figure
is the latter case: bilinear demosaicing smears the synthetic scene's hard coloured edges, which is why SSIM (0.91) is
reported next to it.

## What I learned
<!-- Drafted from the build and the measured results; edit into your own voice. -->
This milestone is where I learned that a camera is a chain of decisions, each of which can hide the next one's mistakes.
Merging an exposure bracket cut clipped pixels from about 7% to under 1%, which is the satisfying result, but building
the mini-ISP showed why its PSNR against the original is only around 18 dB: demosaicing smears hard coloured edges, and
a single number cannot tell you that, so I also report SSIM. The calibration lab changed how I read error numbers at
all. I had been treating RMS reprojection error as *the* quality figure because it is the one the course asks for, and
then I calibrated a camera whose true focal length I knew: RMS stayed flat at 0.41 px whether I used 3 views or 15,
while the focal length error moved by a factor of three. RMS measures self-consistency, not accuracy, and I would not
have known that from real photos, because with real photos there is nothing to check against. The ID rectifier taught
the same lesson about proxies: my first measure of whether the lighting fix helped was plain contrast, which went *down*
while the text became easier to read, so I replaced it with how much of the clean card's ink survives thresholding — and
then finally got a real OCR engine running and could check both against actual character accuracy. What I found there
was mixed rather than flattering: the correction helps under shadow and hurts at night.
