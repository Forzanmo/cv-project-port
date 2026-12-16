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
