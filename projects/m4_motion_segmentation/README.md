# Milestone 4: Motion & Segmentation Toolkit

Projects 16-17. Each module's docstring states the pipeline from the course brief and which stretch goal it implements. Run any of them with `python -c "from cvkit import registry; print(registry.get(<id>).run().summary)"`, through `python app.py`, or through the MCP server. Results live in [`reports/SCOREBOARD.md`](../../reports/SCOREBOARD.md).

Project 16 runs on a synthetic junction: it counts correctly but classifies cars poorly (adjacent vehicles merge under
MOG2). Project 17 runs on real ShanghaiTech Part B when present: MAE ~66 vs ~69 for an edge-density baseline on scenes
averaging 116 people, a weak result (hand-crafted features cannot count heads). On the synthetic fallback it does much better.
