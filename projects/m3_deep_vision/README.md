# Milestone 3: Deep Vision

Projects  CNN + Transfer Learning:13-15, 18. Each module's docstring states the pipeline from the course brief and which stretch goal it implements. Run any of them with `python -c "from cvkit import registry; print(registry.get(<id>).run().summary)"`, through `python app.py`, or through the MCP server. Results live in [`reports/SCOREBOARD.md`](../../reports/SCOREBOARD.md).

**Project 14 has real data (AHCD, 28 letters): 85.7% character accuracy, 22.5% word accuracy. Projects 13, 15 and 18 are smoke tests until real data is added.** See `data/README.md`. They report a classical-baseline vs
frozen-feature-head comparison, a confusion matrix, per-class precision/recall, and an occlusion map. Project 18 also
reports sensitivity against the accuracy an "always normal" model would get.

## What I learned
<!-- Drafted from the build and the measured results; edit into your own voice. -->
Real data humbled every classifier here. On 38-class PlantVillage at 32x32 pixels, colour, texture and edge features with
a linear head reach about 70%, against about 41% for the nearest-neighbour baseline, which is a real and useful gap. On
real and fake faces the same approach is close to chance, which tells me those fakes are not detectable from such hand-made
features at all and that this project genuinely needs a pretrained backbone, a step I wrote but could not test offline. On
Arabic characters I got about 86% per letter but only 22% per word, because segmentation and classification errors
compound. The synthetic stand-ins were worth building so everything runs with no downloads, but they scored near 100%,
so I now label every synthetic run a smoke test instead of a result. Medical imaging is still on a stand-in, and the
class-imbalance reporting (sensitivity against what an always-normal model would score) matters more there than accuracy.
