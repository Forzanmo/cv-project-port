# Egypt Vision Lab

All 18 CSE381 computer-vision capstone projects **and ten of the course's labs** (MSA University, Prof. Ghada
Abdelhady), in one repository organised as the four portfolio milestones, with two additions that go beyond the brief:

1. **An agent interface.** Every project is exposed as a typed [MCP](https://modelcontextprotocol.io) tool, so an
   AI assistant can chain them: *"scan this page, then grade the bubble sheet, then give me the item analysis."*
2. **Machine-verified results.** CI re-runs all 18 projects, the eight classical labs and a lighting-robustness
   benchmark on every push, and writes [`reports/SCOREBOARD.md`](reports/SCOREBOARD.md) and
   [`reports/LABS.md`](reports/LABS.md). Numbers in this repo come from a run, not from a hand edit.

![demo](assets/p01_document_scanner.gif)

## Result

Leaf-disease classifier: **85.3%** with a frozen MobileNetV3 vs **41.1%** classical kNN baseline (real PlantVillage,
38 classes) · Camera calibration: RMS reprojection error **0.415 px**, focal length recovered to within 0.29%

## The 18 projects

| Milestone | Projects | Folder |
|---|---|---|
| 1. Classical Vision Toolkit | 1 Document scanner, 2 Lane detector, 3 Panorama stitcher, 4 Coin counter, 5 Bubble-sheet grader, 6 Court lines | [`projects/m1_classical_toolkit`](projects/m1_classical_toolkit) |
| 2. Camera & Image Pipeline Suite | 7 Parking occupancy, 8 Produce sizer, 9 ID rectifier, 10 HDR fusion, 11 ISP demo, 12 AR guide | [`projects/m2_camera_pipeline`](projects/m2_camera_pipeline) |
| 3. Deep Vision: Transfer Learning | 13 Leaf disease, 14 Arabic OCR, 15 Deepfake detector, 18 Medical screening | [`projects/m3_deep_vision`](projects/m3_deep_vision) |
| 4. Motion & Segmentation | 16 Vehicle counter, 17 Crowd density | [`projects/m4_motion_segmentation`](projects/m4_motion_segmentation) |

Tiers from the catalog: Tier 1 = projects 1-6, Tier 2 = 7-12, Tier 3 = 13-18. Each project's module docstring states its
pipeline and which stretch goal from the brief it implements.

## The labs

The portfolio guide builds its four milestones from **lab** work, not from the capstone briefs, so the labs are here
too, in [`labs/`](labs), grouped into the same four milestones: filtering and pyramids, a Canny+Hough lane parameter
study, Harris from scratch, the SIFT/ORB ratio-test ablation, camera calibration, a CIFAR-10 CNN, MobileNetV2 transfer
learning on flowers, Lucas-Kanade tracking, background subtraction, and the segmentation IoU/Dice table. Each is scored
against a reference implementation or exact ground truth rather than judged by eye. Results:
[`reports/LABS.md`](reports/LABS.md).

## How to run

```bash
git clone https://github.com/Forzanmo/cv-project-port
cd cv-project-port
pip install -r requirements.txt   # Python 3.13, the version the pins were tested on
python app.py                     # one Gradio app, 18 tabs, opens in the browser
```

More commands:

```bash
pytest                            # 50 tests, ~4 minutes
python -m reports.benchmark 2     # all 18 projects + robustness table
python -m labs.run_all            # the eight classical labs  (--heavy adds labs 10 and 11)
python -m mcp_server.server       # MCP server on stdio
```

For the Tier-3 projects' pretrained backbone and the two training labs:

```bash
pip install -r requirements-torch.txt
CVKIT_BACKBONE=torch CVKIT_BACKBONE_STRICT=1 python scripts/real_data_results.py
```

`CVKIT_BACKBONE_STRICT=1` makes a broken torch install raise instead of quietly reverting to classical features. The
silent version of that fallback is how this repo once reported "learned" numbers that were nothing of the kind.

### Online demo

Not live yet. Deploying `app.py` as a Hugging Face Gradio Space was tried on 16 December 2026 and failed: Hugging Face
now requires a paid PRO plan to host Gradio Spaces on its free CPU tier (Static Spaces are still free). Until a hosted
demo exists, run it locally with `python app.py`.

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
- It can **hurt**: for the parking counter at night, per-bay accuracy falls from 90.2% to 44.6%, because CLAHE
  amplifies sensor noise into the edge-density signal that project relies on.
- Several projects (coin counter, produce sizer, court lines) find nothing at all under some conditions, with or without
  the stage. Those cells say "failed", they are not averaged away.

So the finding is not "a shared enhancement stage helps everything". It is "it helps darkness-limited projects and can
break noise-limited ones, so it should be chosen per project", which the benchmark makes measurable.

Project 9's OCR, once it was finally run, says the same thing with real character accuracy rather than a proxy: the
stage lifts a clean card from 98.6% to 99.3% and a shadowed one from 90.2% to 91.0%, but **drops a night card from
93.8% to 92.4%**. These come from a local easyocr run; unlike the other numbers here, no committed results file records
them yet.

The labs ask the same kind of question of the methods themselves, and get the same shape of answer. Lab 13 finds
GrabCut is the only one of five segmentation methods that survives bad light (IoU 0.982 under shadow, where Otsu,
k-means and watershed all fall below 0.25) while being only second-best on clean scenes. Lab 12b finds the background
subtractor with the best overall foreground IoU (KNN, 0.764) is the one that has completely lost an object that parked,
while the slow running average scores 0.692 and keeps 94% of it. There is rarely a method that wins at everything, and
a single headline number hides which question it won.

## Results on real data

Five Tier-3 projects run on real datasets with a **frozen ImageNet MobileNetV3** backbone and a linear head.
Nothing anywhere in this repo is fine-tuned; the briefs ask for a frozen backbone plus a new head, and every metric
names the backbone that produced it. Full output: [`reports/REAL_DATA_RESULTS.md`](reports/REAL_DATA_RESULTS.md).

| # | Project | Dataset | Classical baseline | Frozen MobileNetV3 |
|---|---|---|---|---|
| 13 | Leaf disease | PlantVillage 32x32, 38 classes | 41.1% | **85.3%** |
| 14 | Arabic OCR | AHCD, 28 letters | — | **87.1%** per character, 25.0% per word |
| 15 | Deepfake detector | Yonsei real-and-fake faces | 54.4% | 53.6% |
| 17 | Crowd density | ShanghaiTech Part B | MAE 68.5 | **MAE 30.8** |
| 18 | Medical screening | RetinaMNIST, 5 severity grades | 70.7% | 72.0% |

**The two rows that did not improve are the most useful ones.** A pretrained ImageNet backbone made the deepfake
detector slightly *worse* than its own classical baseline, and both are barely above chance. ImageNet features describe
what an image is *of*, and are trained to be invariant to exactly the compression and blending artefacts a face swap
leaves behind. A Haar face-crop stage runs first, but I did not record its hit rate in a results file, so I make no claim about it here. That brief needs a fine-tuned or artefact-specific model, and saying so is a better answer than a number.

On RetinaMNIST, 72.0% test accuracy is **below** what always predicting "normal" would score on the same 75 test
images (56 are grade 0, so 74.7%). The 70.2% figure in the results file is the normal share of the whole sampled pool,
not of the test set, so it is the wrong comparison. Stratified by severity, with grade 0 counted as normal, the model gets 71% of grade-0 cases right, 50% of 4 grade-1 cases, 100% of 4 grade-2, 67% of 9 grade-3 and 100% of 2 grade-4. Those counts are tiny, so the severity pattern is not yet reliable.

## Read this before quoting any number

- **Tier 1 and 2 results are on synthetic scenes.** They are useful because ground truth is exact (a generated coin
  scene *knows* it holds EGP 5.50) and because CI can run with no data at all. They are not evidence about real
  photographs. Every brief in those tiers says "self-captured", and that is still the largest outstanding gap — see
  [`docs/HANDOFF.md`](docs/HANDOFF.md).
- **`reports/SCOREBOARD.md` is the synthetic run; `reports/REAL_DATA_RESULTS.md` is the real one.** CI has no
  datasets, so its scoreboard stays synthetic by construction. Synthetic runs of the learned projects are prefixed
  `[SMOKE TEST on synthetic data, not a result]` and carry `is_real_data: false`, because their stand-ins are easy to
  separate and score near 100%.
- **Most lab results are on generated data on purpose.** For three of them it is the only way to state an error at all:
  calibration against real photos can only report RMS reprojection error, which measures self-consistency rather than
  accuracy — lab 6 shows RMS staying flat at 0.41 px from 3 to 15 views while the focal-length error moves by a factor
  of three. See [`labs/README.md`](labs/README.md).
- **Known weak spot:** project 16's classifier mislabels cars on the synthetic junction (MOG2 merges adjacent vehicles
  into one blob); counting is right, per-class accuracy is about 70%.
- **Project 11's PSNR is a round-trip number unless you give it a phone JPEG.** With one file, the source is both what
  the Bayer frame was simulated from and the reference, so the 17.8 dB figure measures loss through our own pipeline,
  not our ISP against a phone's. `comparison_reference` in the metrics says which ran.
- **Calibration is validated but not yours.** Lab 6 recovers a known camera's focal length to 0.29%, and projects 7, 12
  and 16 consume a `calibration.npz`. None of it has been run on a real phone yet, which needs a printed checkerboard.

See [`docs/COMPLIANCE.md`](docs/COMPLIANCE.md) for a project-by-project check against the course briefs and portfolio guide, including what is not met.

## Layout

```
cvkit/            shared library: classical ops, geometry, imaging (ISP/HDR), learning, metrics, viz, synthetic scenes
projects/         the 18 capstone projects, one module each, grouped by milestone
labs/             the course's labs, grouped into the same four milestones, with their own runner
mcp_server/       MCP server generated from the project registry
reports/          benchmark + generated SCOREBOARD.md, REAL_DATA_RESULTS.md, LABS.md
tests/            registry, per-project, per-lab, and MCP tests
app.py            Gradio demo, one tab per project, each with a pipeline-stage slider
.github/workflows CI: tests, run-all, labs, robustness benchmark, scoreboard
```

## What I learned

<!-- Drafted from the build and the measured results; edit into your own voice. -->
The most useful thing this project taught me is how easily a good-looking number can be meaningless. On my synthetic
deepfake set a simple classifier scored 100%; on the real faces the same code scored about 54%, barely above a coin
flip, so the synthetic number had only proved that my generator was easy. Then I added the pretrained backbone that was
supposed to fix it, and the score went *down*. That was the moment the project stopped being about getting results and
started being about understanding them: ImageNet features are trained to describe what a photo is of and to ignore
exactly the compression and blending artefacts a face swap leaves behind, so a better general-purpose model is not a
better forgery detector. The same swap took my leaf-disease classifier from 41% (kNN baseline) to 85%, which is what made the contrast
legible.

I also learned to distrust the error measures themselves. I had been quoting RMS reprojection error as the quality
figure for camera calibration because that is the number the course asks for; then I calibrated a camera whose true
focal length I knew, and RMS stayed flat at 0.41 px whether I used 3 views or 15 while the focal-length error moved by
a factor of three. RMS measures how well a fit explains its own corners, not whether it is right, and I could only have
discovered that by generating the data. The vehicle counter had a quieter version of the same problem: it reported
speeds in km/h for months from a metres-per-pixel figure I had simply assumed, and which turned out to be about four
times too large.

Two habits came out of this that I expect to keep. The first is scoring candidates instead of trusting a heuristic: my
page-corner detector was 50 pixels out on a third of pages because it trusted the most extreme Hough line, and
generating several candidates and scoring each by how much of its border actually sits on an edge brought the worst case
from 57 px to 3 px. The second is reporting the cases where something did not work. It is tempting to keep only the
arms that won, and the repo would read better for it, but the parking counter that CLAHE wrecked and the deepfake
detector the backbone did not save are the two things in here I actually understand.

## Built with

Python · OpenCV · NumPy · scikit-learn · scikit-image · Gradio · MCP. CSE381 Computer Vision, MSA University. MIT licence.
