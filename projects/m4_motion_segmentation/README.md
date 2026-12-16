# Milestone 4: Motion & Segmentation Toolkit

Projects 16-17. Each module's docstring states the pipeline from the course brief and which stretch goal it implements. Run any of them with `python -c "from cvkit import registry; print(registry.get(<id>).run().summary)"`, through `python app.py`, or through the MCP server. Results live in [`reports/SCOREBOARD.md`](../../reports/SCOREBOARD.md).

Project 16 runs on a synthetic junction: it counts correctly but classifies cars poorly (adjacent vehicles merge under
MOG2). Project 17 runs on real ShanghaiTech Part B when present: MAE ~66 vs ~69 for an edge-density baseline on scenes
averaging 116 people, a weak result (hand-crafted features cannot count heads). On the synthetic fallback it does much better.

## What I learned
<!-- Drafted from the build and the measured results; edit into your own voice. -->
Motion is where a method's assumptions show up fastest. Background subtraction counted every vehicle correctly on my
synthetic junction, but when two vehicles drove close together it merged them into one blob and the classifier then
mislabelled cars as trucks, so correct totals and correct classes are separate problems. I tried to fix it by slowing
the background model and widening the morphological close, and it got worse, which was a useful reminder to keep the
version that worked and write down the limit rather than keep tuning. For the crowd estimator the lesson was about
the gap between a demo and a result: on synthetic crowds my regression halved the error of an edge-density baseline,
but on real ShanghaiTech scenes it only improved from about 69 to 66 on crowds averaging 116 people. Hand-made features
cannot count heads, and that is the honest finding.
