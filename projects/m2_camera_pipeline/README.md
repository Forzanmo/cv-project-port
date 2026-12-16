# Milestone 2: Camera & Image Pipeline Suite

Projects 7-12. Each module's docstring states the pipeline from the course brief and which stretch goal it implements. Run any of them with `python -c "from cvkit import registry; print(registry.get(<id>).run().summary)"`, through `python app.py`, or through the MCP server. Results live in [`reports/SCOREBOARD.md`](../../reports/SCOREBOARD.md).

| # | Project | Key result (synthetic scenes) |
|---|---|---|
| 7 | Parking occupancy | ~99% per-bay accuracy |
| 8 | Produce sizer | ~1% diameter error against a reference card |
| 9 | ID rectifier | text legibility proxy improves under night/shadow; OCR hook needs tesseract or easyocr |
| 10 | HDR fusion | clipped pixels fall from ~6.7% to ~0.2% |
| 11 | ISP demo | stage-by-stage output; SSIM 0.91 vs reference, PSNR ~18 dB (see top-level note) |
| 12 | AR guide | 100% marker detection, pose via solvePnP with assumed intrinsics (no real calibration set) |

## What I learned
<!-- Drafted from the build and the measured results; edit into your own voice. -->
This milestone is where I learned that a camera is a chain of decisions, each of which can hide the next one's mistakes.
Merging an exposure bracket cut clipped pixels from about 7% to under 1%, which is the satisfying result, but building
the mini-ISP showed why its PSNR against the original is only around 18 dB: demosaicing smears hard coloured edges, and
a single number cannot tell you that, so I also report SSIM. I also found that my first measure of "did the lighting fix
help the ID card" was misleading, because plain contrast went down while the text became easier to read. I replaced it
with how much of the clean card's ink survives thresholding. Two things I did not finish properly are worth saying: the
produce sizer and the AR guide use a reference card and assumed camera intrinsics rather than a real calibration, so
their millimetre and distance figures are only as good as that shortcut.
