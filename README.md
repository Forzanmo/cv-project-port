# Egypt Vision Lab

All 18 CSE381 computer-vision capstone projects (MSA University, Prof. Ghada Abdelhady), in one repository
organised as the course's four portfolio milestones, with two additions that go beyond the brief:

1. **An agent interface.** Every project is exposed as a typed [MCP](https://modelcontextprotocol.io) tool, so an
   AI assistant can chain them: *"scan this page, then grade the bubble sheet, then give me the item analysis."*
2. **Machine-verified results.** CI re-runs all 18 projects and a lighting-robustness benchmark on every push and
   writes [`reports/SCOREBOARD.md`](reports/SCOREBOARD.md). Numbers in this repo come from a run, not from a hand edit.

![demo](assets/p01_document_scanner.png)

## The 18 projects

| Milestone | Projects | Folder |
|---|---|---|
| 1. Classical Vision Toolkit | 1 Document scanner, 2 Lane detector, 3 Panorama stitcher, 4 Coin counter, 5 Bubble-sheet grader, 6 Court lines | [`projects/m1_classical_toolkit`](projects/m1_classical_toolkit) |
| 2. Camera & Image Pipeline Suite | 7 Parking occupancy, 8 Produce sizer, 9 ID rectifier, 10 HDR fusion, 11 ISP demo, 12 AR guide | [`projects/m2_camera_pipeline`](projects/m2_camera_pipeline) |
| 3. Deep Vision: Transfer Learning | 13 Leaf disease, 14 Arabic OCR, 15 Deepfake detector, 18 Medical screening | [`projects/m3_deep_vision`](projects/m3_deep_vision) |
| 4. Motion & Segmentation | 16 Vehicle counter, 17 Crowd density | [`projects/m4_motion_segmentation`](projects/m4_motion_segmentation) |

Tiers from the catalog: Tier 1 = projects 1-6, Tier 2 = 7-12, Tier 3 = 13-18. Each project's module docstring states its
pipeline and which stretch goal from the brief it implements.

## How to run

```bash
git clone https://github.com/Forzanmo/cv-project-port
cd cv-project-port
pip install -r requirements.txt   # Python 3.13, the version the pins were tested on

python app.py                     # one Gradio app, 18 tabs
HF_TOKEN=hf_... python scripts/deploy_space.py <user>/egypt-vision-lab   # publish as a free Space
pytest                            # 34 tests, ~1 minute
python -m reports.benchmark 2     # all 18 projects + robustness table, ~5 minutes
python -m mcp_server.server       # MCP server on stdio
```

Every project runs with no data downloaded, on synthetic scenes with exact ground truth. Real data, when present
under `data/`, is used instead (see [`data/README.md`](data/README.md)).

### Use it from Claude (MCP)

```json
{ "mcpServers": { "egypt-vision-lab": {
    "command": "python", "args": ["-m", "mcp_server.server"], "cwd": "/path/to/cv-project-port" } } }
```

That gives an assistant 20 tools: `cv_document_scanner` ... `cv_medical_screening`, plus `cv_list_projects` and
`cv_robustness`. Tool schemas are generated from the project registry, so they cannot drift from the code.

## The central experiment: does one enhancement stage help everything?

Projects 9, 10 and 11 are about repairing bad light (white balance, CLAHE, HDR, ISP). Rather than leaving them as
isolated demos, `cvkit.harsh.enhance` is a preprocessing stage **every** project can switch on, and `cvkit.harsh.degrade`
simulates sun glare, night, hard shadow and low contrast. The benchmark runs ten projects under each condition with
and without the stage and reports both.

**The result is mixed, and the table shows it** ([`reports/SCOREBOARD.md`](reports/SCOREBOARD.md)):

- It helps a lot where the failure is *darkness*: at night the bubble grader goes from 0% to 100% mark-reading
  accuracy, and the document scanner's ink IoU from 0.58 to 0.85.
- It does little, or nothing, for shadow, glare and low contrast in most projects.
- It can **hurt**: for the parking counter at night, per-bay accuracy falls from about 99% to about 22%, because CLAHE
  amplifies sensor noise into the edge-density signal that project relies on.
- Several projects (coin counter, produce sizer, court lines) find nothing at all under some conditions, with or without
  the stage. Those cells say "failed", they are not averaged away.

So the finding is not "a shared enhancement stage helps everything". It is "it helps darkness-limited projects and can
break noise-limited ones, so it should be chosen per project", which the benchmark makes measurable.

## Read this before quoting any number

- **Most other results here are on synthetic scenes.** They are useful because ground truth is exact (a generated coin scene
  *knows* it holds EGP 5.50) and because CI can run with no data. They are not evidence about real photographs.
- **Real data so far: projects 14 (AHCD) and 17 (ShanghaiTech Part B).** Those results are in
  [`reports/REAL_DATA_RESULTS.md`](reports/REAL_DATA_RESULTS.md) (character accuracy 85.7%, word accuracy 22.5%; crowd-count
  MAE about 66 on scenes averaging 116 people, which is poor: hand-crafted features cannot count heads the way a CNN does).
  CI has no datasets, so its scoreboard stays synthetic.
- **Projects 13, 15 and 18 are smoke tests until you add real data.** Their synthetic stand-ins are easy to separate
  (project 15 scores 100%), so their summaries are prefixed `[SMOKE TEST on synthetic data, not a result]` and their
  metrics carry `is_real_data: false`. Drop the real datasets in `data/` and re-run to get real numbers.
- **The "learned" arm uses classical colour+LBP+HOG features unless torch is installed.** `pip install -r
  requirements-torch.txt` and set `CVKIT_BACKBONE=torch` to use a frozen ImageNet MobileNetV3 instead. Each result names
  the backbone that produced it. No network is fine-tuned anywhere in this repo; the briefs ask for a frozen backbone and a new head.
- **Known weak spot:** project 16's classifier mislabels cars on the synthetic junction (MOG2 merges adjacent vehicles
  into one blob); counting is right, per-class accuracy is about 70%.
- Project 11's PSNR against the reference is low (about 18 dB) because bilinear demosaicing smears the synthetic
  scene's hard coloured edges; SSIM is 0.91.

See [`docs/COMPLIANCE.md`](docs/COMPLIANCE.md) for a project-by-project check against the course briefs and portfolio guide, including what is not met.

## Layout

```
cvkit/            shared library: classical ops, geometry, imaging (ISP/HDR), learning, metrics, viz, synthetic scenes
projects/         the 18 projects, one module each, grouped by milestone
mcp_server/       MCP server generated from the project registry
reports/          benchmark + generated SCOREBOARD.md
tests/            registry, per-project, and MCP tests
app.py            Gradio demo, one tab per project
.github/workflows CI: tests, run-all, robustness benchmark, scoreboard
```

## What I learned

<!-- Drafted from the build and the measured results; edit into your own voice. -->
The most useful thing this project taught me is how easily a good-looking number can be meaningless. On my synthetic
deepfake set a simple classifier scored 100%; on the real faces the same code scored about 58%, barely above a coin flip,
so the synthetic number had only proved that my generator was easy. The Arabic OCR result taught the same lesson from the
other side: 86% accuracy per character sounds strong, but reading whole words came out at 22%, because every letter
must be segmented and classified correctly and the errors multiply. I also went in assuming one shared enhancement stage
(white balance plus CLAHE) would make every project more robust, and the benchmark said otherwise: it rescued the
bubble-sheet grader at night but wrecked the parking counter, because it amplified sensor noise that project depended on.
Writing that down honestly, rather than keeping only the cases where it worked, felt more like engineering than the
tidier story would have. Finally, building the tool layer for an AI assistant (the MCP server) showed me that a clean
shared registry, where each project declares its inputs once, is what lets one codebase feed a demo app, an agent
interface and the tests without drifting apart.

## Built with

Python · OpenCV · NumPy · scikit-learn · scikit-image · Gradio · MCP. CSE381 Computer Vision, MSA University. MIT licence.
