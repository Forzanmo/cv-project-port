# Milestone 4: Motion & Segmentation Toolkit

Projects 16-17. Each module's docstring states the pipeline from the course brief and which stretch goal it implements. Run any of them with `python -c "from cvkit import registry; print(registry.get(<id>).run().summary)"`, through `python app.py`, or through the MCP server. Results live in [`reports/SCOREBOARD.md`](../../reports/SCOREBOARD.md).

Both run on synthetic scenes. Project 16 counts correctly but classifies cars poorly (adjacent vehicles merge under
MOG2). Project 17 reduces counting error from MAE ~11 to ~8.5 versus an edge-density baseline, and flags rate of increase.
