# Milestone 3: Deep Vision

Projects  CNN + Transfer Learning:13-15, 18. Each module's docstring states the pipeline from the course brief and which stretch goal it implements. Run any of them with `python -c "from cvkit import registry; print(registry.get(<id>).run().summary)"`, through `python app.py`, or through the MCP server. Results live in [`reports/SCOREBOARD.md`](../../reports/SCOREBOARD.md).

**Project 14 has real data (AHCD, 28 letters): 85.7% character accuracy, 22.5% word accuracy. Projects 13, 15 and 18 are smoke tests until real data is added.** See `data/README.md`. They report a classical-baseline vs
frozen-feature-head comparison, a confusion matrix, per-class precision/recall, and an occlusion map. Project 18 also
reports sensitivity against the accuracy an "always normal" model would get.
