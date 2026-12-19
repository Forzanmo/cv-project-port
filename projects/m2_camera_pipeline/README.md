# Milestone 2: Camera & Image Pipeline Suite

![Synthetic milestone demo](../../assets/p11_isp_demo.gif)

*Illustration from a synthetic smoke-test scene, not the accompanying real-data result.*

[All milestones](../../README.md) · [Portfolio readiness](../../docs/internal/PORTFOLIO_READINESS.md)

## Result

Camera calibration: RMS reprojection error 0.415 px, focal length recovered to within 0.29% (synthetic checkerboard, known camera) · Parking: 80.5% per-bay accuracy on 891 real bays (30 aerial car parks); 99.17% on the synthetic clip

## How to run

```bash
git clone https://github.com/Forzanmo/cv-project-port
cd cv-project-port
pip install -r requirements.txt
python -c "from cvkit import registry; [print(i, registry.get(i).run().summary) for i in (7, 8, 9, 10, 11, 12,)]"
python app.py    # the same projects, one tab each
```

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
| 8 | Produce sizer | ~2% diameter error against a validated ID-1 reference card; refuses to measure when the card cannot be validated (harsh sun, night, shadow, low contrast) |
| 9 | ID rectifier | OCR character accuracy (Tesseract, synthetic cards): 100% → 99.5% clean, 34.9% → 22.0% shadow, 86.9% → 31.6% night with the correction stage on; see below |
| 10 | HDR fusion | clipped pixels fall from ~6.7% to ~0.2% |
| 11 | ISP demo | 5 stages, now behind a **slider** in the app; SSIM 0.93 vs reference, PSNR ~28.9 dB (see below); takes real RAW via `raw=` |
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

The OCR stretch goal is now recorded by `python scripts/ocr_evidence.py 3`, which writes
[`reports/ocr_results.json`](../../reports/ocr_results.json) with the engine, commit and every run. With Tesseract 5.3.4
(`pytesseract` 0.3.13) on 3 seeded synthetic cards per condition:

| Condition | Character accuracy, correction off | Correction on |
|---|---|---|
| Clean | 100.0% | 99.5% |
| Shadow | 34.9% | 22.0% |
| Night | 86.9% | 31.6% |
| Harsh sun | 75.4% (card found in 1 of 3 runs) | 69.3% |

So with Tesseract the white-balance + CLAHE stage **does not help OCR**: it is neutral on a clean card and lowers shadow
and night accuracy. An earlier local run with easyocr reported 98.6% to 99.3% (clean), 90.2% to 91.0% (shadow) and 93.8%
to 92.4% (night); that run left no results file, so it is not counted as evidence. Rerun the script with easyocr installed
to record it. An earlier 8.7% figure was a scoring bug: the full OCR output was compared against the card's title alone.
All of these cards are synthetic; no real ID photo has been scored.

## Project 11 — the stage slider

The brief asks for "a slider to step through stages". Every tab of `app.py` now has one, over `Result.frames`, with the
all-at-once gallery moved into a collapsed panel beneath it. For the phone-JPEG comparison, pass `phone_jpeg=` with your
phone's own JPEG of the same shot; with only one file supplied, `comparison_reference` in the metrics says plainly that
the PSNR is round-trip loss through our own pipeline and **not** a comparison against a phone's ISP. The 28.9 dB figure
is the latter case: bilinear demosaicing smears the synthetic scene's hard coloured edges, which is why SSIM (0.93) is
reported next to it. (Before 17 Dec 2026 this read 17.8 dB because the RGGB pattern was demosaiced with OpenCV's
offset-named code, which swapped red and blue; a regression test now checks every pattern.)

## What I learned

> **Pending owner review.** The guide asks for a short personal reflection, and only the repository's owner can
> write it. Until then, this section lists what the measured results show, not a personal account.

**Learning outcomes supported by the measured results**

Camera geometry, lighting and image formation are related but not interchangeable. The calibration experiment recovered a known focal length to within about 0.3%, while the ISP demo exposes each transformation from simulated Bayer data to RGB. The lighting benchmark also shows that contrast enhancement can help OCR while hurting parking occupancy; an enhancement should be chosen from measured task-specific results.

## Built with

Python · OpenCV · NumPy · Tesseract. CSE381 Computer Vision, MSA University. MIT licence.
