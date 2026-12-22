# Egypt Vision Lab

Eighteen computer-vision pipelines (the CSE381 capstone briefs, MSA University, Prof. Ghada Abdelhady) and ten of the
course's labs, built on one shared toolkit, [`cvkit`](cvkit). Every pipeline is also a typed tool on an
[MCP](https://modelcontextprotocol.io) server, so an AI assistant can call and chain them. Results on real datasets
come with their provenance (commit, dataset SHA-256, seed), and CI re-runs the 18 projects and the eight classical labs on every push.
Where a number comes from a synthetic scene, it says so.

**Submission snapshot `v1.1.0-submission`:** start with the [instructor guide](docs/INSTRUCTOR_GUIDE.md). Some course requirements are
still open and are listed in the [release notes](docs/RELEASE_NOTES.md).

**Live demo:** [static-publish.vercel.app](https://static-publish.vercel.app): small browser versions of
projects 1, 4, 5, 7 and 11 and Lab 11's flower classifier run in your browser. The other projects are shown there as recorded results, not run.
Its Code and Evidence links need access to this private repository.

## Architecture

```mermaid
flowchart LR
  subgraph SRC["Data sources"]
    SYN["Synthetic scenes<br/>cvkit/synth.py"]
    PUB["Public datasets in data/<br/>(DATASET_REGISTER)"]
    CLIP["Public clips in data/captures/<br/>(projects 2 and 16)"]
  end
  subgraph KIT["cvkit: shared modules"]
    LOAD["datasets"]
    CORE["classical · geometry<br/>imaging · harsh"]
    ML["learn · metrics · dedupe"]
    OUTV["viz"]
  end
  subgraph WORK["Pipelines"]
    PROJ["projects/m1-m4<br/>18 projects"]
    LABS["labs/m1-m4<br/>10 labs"]
  end
  REG["cvkit/registry.py<br/>one declaration per project"]
  subgraph UI["Interfaces"]
    CLI["CLI: reports.benchmark<br/>labs.run_all · scripts/"]
    MCP["MCP server<br/>mcp_server/server.py"]
    GR["Gradio app.py"]
    WEB["space-static/<br/>browser demo, ONNX"]
  end
  subgraph OUT["Outputs"]
    REP["reports/<br/>SCOREBOARD · LABS<br/>real_data_results.json"]
    ASSET["assets/<br/>figures and GIFs"]
  end
  SYN --> WORK
  PUB --> LOAD
  CLIP --> PROJ
  KIT --> WORK
  PROJ -- "register()" --> REG
  REG --> CLI
  REG --> MCP
  REG --> GR
  LABS --> CLI
  CLI --> REP
  CLI --> ASSET
  PUB -. "space/flower_demo.py:<br/>MobileNetV2 + head on Flowers-102" .-> WEB
```

The registry is the hub: each project declares its parameters once, and the CLI runner, the MCP tool schemas and the
Gradio form are all generated from that declaration. The browser demo runs without Python: it loads a flower
classifier (frozen MobileNetV2 and a trained head, the method of lab 11) exported to ONNX.

## Pipeline view

| Milestone | Projects | Core algorithms | Data | Headline on real or public data |
|---|---|---|---|---|
| [1. Classical toolkit](projects/m1_classical_toolkit) | 1-6 | Canny, contours, homography, HoughLinesP, SIFT/ORB + RANSAC, HoughCircles | synthetic; public dashcam clips for 2 | Project 2: both lane lines found in 96.5% of 1260 frames of a public dashcam clip, no ground truth ([evidence](reports/PUBLIC_FOOTAGE_RESULTS.md)) |
| [2. Camera and image pipeline](projects/m2_camera_pipeline) | 7-12 | MOG2 + edge density, GrabCut, rectification + CLAHE, HDR merge, ISP stages, ArUco + solvePnP | real aerial car-park stills for 7; synthetic for 8-12 | Project 7: per-bay accuracy 80.5% on 891 annotated bays over 30 car parks ([evidence](reports/REAL_DATA_RESULTS.md)) |
| [3. Deep vision](projects/m3_deep_vision) | 13, 14, 15, 18 | frozen MobileNetV3 features + trained linear heads, next to a classical kNN baseline | real: PlantVillage, AHCD, real/fake faces, RetinaMNIST | Project 13: 85.3% vs 41.1% for the kNN baseline, 38 classes ([evidence](reports/REAL_DATA_RESULTS.md)) |
| [4. Motion and segmentation](projects/m4_motion_segmentation) | 16, 17 | MOG2 + centroid tracking + line counting (Kalman/Hungarian comparison arm); density regression on patch features | real: ShanghaiTech Part B for 17; synthetic and one public clip for 16 | Project 17: crowd-count MAE 30.76 vs 68.51 for the baseline ([evidence](reports/REAL_DATA_RESULTS.md)) |

> **What is built, not just used**
> - **Models.** Frozen MobileNetV3 features with trained linear heads for projects
>   [13](projects/m3_deep_vision/p13_leaf_disease.py), [15](projects/m3_deep_vision/p15_deepfake.py) and
>   [18](projects/m3_deep_vision/p18_medical.py); a CNN trained from scratch on CIFAR-10
>   ([lab 10](labs/m3_deep_vision/lab10_cifar10_cnn.py)); MobileNetV2 transfer learning on Flowers-102
>   ([lab 11](labs/m3_deep_vision/lab11_transfer_flowers.py)). Each has a baseline next to it: classical features + kNN
>   for the projects, an MLP for lab 10, the same small CNN trained from scratch for lab 11.
> - **Training and evaluation.** Train/validation/test splits, leakage checks ([`cvkit/dedupe.py`](cvkit/dedupe.py)
>   removes duplicates across classes; project 14 builds its test words only from test-split letters), majority
>   baselines, balanced accuracy and ROC-AUC ([`cvkit/metrics.py`](cvkit/metrics.py)), fixed seeds, and a provenance
>   block with each dataset's SHA-256 in [`real_data_results.json`](reports/real_data_results.json).
> - **Datasets.** Every source, licence and hash is in [DATASET_REGISTER.md](docs/DATASET_REGISTER.md); `data/` is
>   kept under a 2 GB budget ([report](docs/DATASET_BUDGET_REPORT.md)) and never committed.
> - **MCP server.** Written in [`mcp_server/server.py`](mcp_server/server.py) on the low-level `mcp` SDK (its
>   `Server` and stdio transport, no FastMCP). It exposes every registered pipeline as a tool, with the input
>   schema generated from the registry. A real call over stdio,
>   recorded by [`scripts/mcp_example.py`](scripts/mcp_example.py) in
>   [`reports/mcp_example.json`](reports/mcp_example.json):
>
>   ```text
>   tools/call  cv_coin_counter  {}
>   -> "7 coins worth EGP 5.00."   coins_found 7, count_correct true,
>      true_total_egp 5.5, value_error_egp 0.5   (synthetic scene, seed 0)
>   ```

> **Data limitations.**
> - **Real datasets:** projects 7 (aerial car-park stills; their source repository was not recorded), 13, 14, 15, 17
>   and 18 ([results](#results-on-real-data)). Project 14's headline words are composed from isolated real letters. On 1,000
>   real handwritten words it reads **0.1%** ([`P14_HANDWRITING.json`](reports/P14_HANDWRITING.json)): it does not read joined writing.
>   A separate reader trained on whole handwritten words gets 57.0% of unseen words right ([`P14_WORD_READER.json`](reports/P14_WORD_READER.json)).
> - **Public footage (not self-captured):** project 2 on two daytime Udacity dashcam clips (lane-found rate and centre
>   stability only: no ground truth, no night clip), and project 16 on a public car-park aisle clip, not a road or
>   junction, 4 vehicles, cars only: 12 counted vs 4 true (+200%), because background subtraction cuts each car into
>   several boxes that are each counted. A comparison tracker ([`cvkit/tracking.py`](cvkit/tracking.py)) counted 7 vs 4 on the
>   same clip; it was designed after studying that failure, so this is not a blind test. Project 16's classifier is trained on synthetic
>   crops, so no class accuracy is reported from it.
> - **Synthetic only:** projects 1, 3, 4, 5, 6, 8, 9, 10, 11 and 12 have no self-captured data yet; their numbers come
>   from generated scenes and are labelled "synthetic scene". Sources and licences:
>   [DATASET_REGISTER.md](docs/DATASET_REGISTER.md).
> - **Camera calibration:** shown on synthetic checkerboards only (Lab 6 / project 16 scale). Whether the TA accepts
>   that in place of own checkerboard photos is not documented yet.

Two additions go beyond the brief:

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

The owner has approved a single monorepo with four independently documented milestone folders (rather than four separate GitHub repositories). This preserves the shared library while making each milestone easy to navigate. The course's literal four-repository recommendation remains a documented deviation; obtain TA approval if it is being graded as mandatory.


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
pytest                            # about 13 minutes on a GitHub runner
python -m reports.benchmark 2     # all 18 projects + robustness table
python scripts/check_dataset_budget.py   # dataset storage against the 2 GB budget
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

Live at [static-publish.vercel.app](https://static-publish.vercel.app): the ISP preview and a 20-class flower classifier (frozen
MobileNetV2 with an exported head, ONNX Runtime Web) run in the browser, and an uploaded image never leaves it. The full
18-tab Gradio app runs locally with `python app.py`; it is not hosted, because Hugging Face now asks for a paid plan for
Gradio Spaces. Deployment notes: [`space-static/DEPLOYMENT.md`](space-static/DEPLOYMENT.md).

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

Acting on that, the stage now gates itself: `cvkit.harsh.enhance` in `light` and `standard` mode only touches a frame
that is dark (mean L* < 75) or flat (5th-95th percentile L* spread < 40), and returns any other frame unchanged
(`force=True` overrides; `full`, the shadow mode, is not gated). Video projects (2, 7, 16) decide once per clip with
`enhance_clip`, so frames do not flicker between enhanced and raw. On the 10-project benchmark (2 seeds) the cells where
enhancement made the metric worse fell from 13 to 6, and no cell where it helped lost that gain. Parking at night
still drops, because those frames are dark and so are still enhanced.

Project 9's OCR says the same thing with real character accuracy rather than a proxy, and it depends on the OCR engine.
With Tesseract 5.3 (recorded in [`reports/ocr_results.json`](reports/ocr_results.json), 3 seeded synthetic cards per
condition) the stage leaves a clean card about the same (100% to 99.5%) but **lowers shadow (34.9% to 22.0%) and night
(86.9% to 31.6%)**; under harsh sun the card is found in only 1 of 3 runs. An earlier local easyocr run reported the
stage helping under shadow (90.2% to 91.0%); no file records that run, so only the Tesseract numbers are evidence.

The labs ask the same kind of question of the methods themselves, and get the same shape of answer. Lab 13 finds
GrabCut is the only one of five segmentation methods that survives bad light (IoU 0.982 under shadow, where Otsu,
k-means and watershed all fall below 0.25) while being only second-best on clean scenes. Lab 12b finds the background
subtractor with the best overall foreground IoU (KNN, 0.764) is the one that has completely lost an object that parked,
while the slow running average scores 0.692 and keeps 94% of it. There is rarely a method that wins at everything, and
a single headline number hides which question it won.

## Results on real data

Five Tier-3 projects run on real datasets with a **frozen ImageNet MobileNetV3** backbone and a linear head.
Nothing anywhere in this repo is fine-tuned; the briefs ask for a frozen backbone plus a new head, and every metric
names the backbone that produced it. Full output: [`reports/REAL_DATA_RESULTS.md`](reports/REAL_DATA_RESULTS.md),
where projects 13, 14, 17 and 18 come from GitHub Actions run 51115954553 (22 December 2026, commit `d621365`) on public
sources, with the commit, backbone and dataset hashes recorded; 13 and 17 had already reproduced their numbers exactly
on the 17 December runner rerun, as 14 did before the fix described below. Projects 7 and 15 joined later, in a local run with the same provenance recorded (commit, dataset hashes, torch build and compute device): project 15's data is on Kaggle only, so no GitHub runner can fetch it, and project 7's annotated car parks were imported on the same machine. Their numbers are therefore reproduced and provenanced, but not independently repeatable in CI. Both were rerun again on 19 December 2026 on the same machine on CPU (torch 2.13.0+cpu, the pinned build CI uses, TF32 off): project 7 reproduced exactly, and project 15's frozen-backbone score moved from 54.9% (earlier GPU run, torch 2.15.0+cu132) to 55.1%. 

Project 14's word score has changed twice, both times because of a bug. On 19 December its test words stopped reusing
training letters, which lowered it from 25.0% to 20.0%. On 22 December a mismatch was fixed: the classifier trains on letters
trimmed to their ink, but letters cut out of a word arrived with a loose border and looked smaller. Trimming them the same
way, with the same classifier and the same 200 words, moves random letter strings from 20.0% to 47.5% and letters read
inside words from 61.8% to 76.3% (character error rate 0.238, word error rate 0.525). Real words: 49.5% without lexicon, 83.5% with a 2000-word closed-vocabulary lexicon.
Every test word is in that lexicon, so 83.5% is not open OCR accuracy. All these words are composed from isolated AHCD letters. On real
joined handwriting this reader gets 0.1% of words right. A separate
word reader that does not cut letters, trained on real handwriting, gets **57.0%** of 2,212 images of unseen words right
([method and limits](projects/m3_deep_vision/README.md#project-14-on-real-handwriting)).

| # | Project | Dataset | Classical baseline | Frozen MobileNetV3 |
|---|---|---|---|---|
| 13 | Leaf disease | PlantVillage 32x32, 38 classes | 41.1% | **85.3%** |
| 14 | Arabic OCR | AHCD, 28 letters | — | **87.1%** per character, 47.5% per word (200 words composed from isolated letters, GitHub Actions run 51115954553); **0.1%** on 1,000 real handwritten words |
| 15 | Deepfake detector | Yonsei real-and-fake faces | 56.1% | 55.1% (rerun locally, not on the runner: [why](reports/REAL_DATA_RESULTS.md)) |
| 17 | Crowd density | ShanghaiTech Part B | MAE 68.5 | **MAE 30.8** |
| 18 | Medical screening | RetinaMNIST, 5 severity grades | 72.2% | 70.9% |
| 18 | the same, with penalty and threshold chosen on the training images | same 306 test images | sensitivity 53.6% before | **sensitivity 90.7%**, specificity 65.1%, balanced accuracy 77.9% |

**The two rows that did not improve are the most useful ones.** A pretrained ImageNet backbone made the deepfake
detector slightly *worse* than its own classical baseline, and both are barely above chance. ImageNet features describe
what an image is *of*, and are trained to be invariant to exactly the compression and blending artefacts a face swap
leaves behind. A Haar face-crop stage reports an 86.1% detection rate on already-cropped real/fake faces; it is not an in-the-wild detection benchmark. Fake recall by the dataset's own difficulty tiers is easy 0.50, mid 0.47, hard 0.65 -- the tiers do not order the way the names suggest, which is itself a sign the features are not reading the artefacts. 

Artefact-specific features were then tried ([`scripts/deepfake_artefacts.py`](scripts/deepfake_artefacts.py),
[`reports/P15_ARTEFACTS.json`](reports/P15_ARTEFACTS.json)), and the check that came first mattered most: every real photo
uses one JPEG quantization table while 240 of the 960 fakes use others. Features read from the raw files scored ROC-AUC 0.680 in
cross-validation, but only 0.582 against fakes saved like the real photos: most of the gain was file format. With every
image re-encoded the same way, the arm chosen on training data (frozen MobileNetV3 on four full-resolution tiles) reaches
**60.0% balanced accuracy, ROC-AUC 0.642** on the same 588 test images (95% interval 55.7% to 63.9%), against 55.1% and 0.560
before. That is a small real gain on edited photographs, not a usable detector, and it says nothing about video face swaps.

On RetinaMNIST the rerun uses 1,020 images (306 held out). The frozen backbone scores 70.9%, a little **below** its
own classical baseline (72.2%) and only just above always predicting "normal" on the same test set (209 of 306 are
grade 0, so 68.3%). It catches 53.6% of abnormal cases. Stratified by severity, with grade 0 counted as normal, it gets
78.9% of 209 grade-0 cases right, 33.3% of 15 grade-1, 43.3% of 30 grade-2, 63.2% of 38 grade-3 and 71.4% of 14
grade-4.

That head missed almost half of the abnormal cases because it was barely regularised and cut at 0.5. A second head picks
its penalty by five-fold cross-validation and its threshold by cross-validated balanced accuracy, on the training images
only. On the same 306 test images sensitivity rises from 53.6% to 90.7% and balanced accuracy from 66.3% to 77.9%
(ROC-AUC 0.804, PR-AUC 0.593); the price is specificity, down from 79.0% to 65.1%. On RetinaMNIST's official test split (400
images) it reaches 79.0% balanced accuracy, sensitivity 86.7% and specificity 71.3%. Research and educational use only.
The earlier run (72.0% on 75 test images, below a 74.7% baseline) used a smaller sample and is superseded.

## Read this before quoting any number

- **Tier 1 and 2 results are on synthetic scenes.** They are useful because ground truth is exact (a generated coin
  scene *knows* it holds EGP 5.50) and because CI can run with no data at all. They are not evidence about real
  photographs. Every brief in those tiers says "self-captured", and that is still the largest outstanding gap — see
  [`docs/internal/HANDOFF.md`](docs/internal/HANDOFF.md).
- **`reports/SCOREBOARD.md` is the synthetic run; `reports/REAL_DATA_RESULTS.md` is the real one.** CI has no
  datasets, so its scoreboard stays synthetic by construction. Synthetic runs of the learned projects are prefixed
  `[SMOKE TEST on synthetic data, not a result]` and carry `is_real_data: false`, because their stand-ins are easy to
  separate and score near 100%.
- **Most lab results are on generated data on purpose.** For three of them it is the only way to state an error at all:
  calibration against real photos can only report RMS reprojection error, which measures self-consistency rather than
  accuracy — lab 6 shows RMS staying flat at 0.41 px from 3 to 15 views while the focal-length error moves by a factor
  of three. See [`labs/README.md`](labs/README.md).
- **Known weak spot, partly fixed:** project 16's classifier was trained on ground-truth boxes but scored on MOG2
  boxes, which come out shorter than the vehicle and split large ones, so the footprint it learned was not the one it
  was shown and it never found a car. Trained on the detector's own boxes, per-vehicle class accuracy on the synthetic
  junction averages 85.8% over seeds 0-3 (was 54.4%, and 57.1% at seed 0), with a car found on every seed
  ([`reports/P16_SEEDS.json`](reports/P16_SEEDS.json)). Seed 2 is still at 60.0%, and seeds 1 and 2 count 6 and 5 of
  their 7 vehicles.
- **Project 11's PSNR is a round-trip number unless you give it a phone JPEG.** With one file, the source is both what
  the Bayer frame was simulated from and the reference, so the 28.9 dB figure measures loss through our own pipeline,
  not our ISP against a phone's. Real RAW input (`raw=` a `.npy` mosaic, or a camera RAW with rawpy) is also accepted. `comparison_reference` in the metrics says which ran.
- **Calibration is validated but not yours.** Lab 6 recovers a known camera's focal length to 0.29%, and projects 7, 12
  and 16 consume a `calibration.npz`. None of it has been run on a real phone yet, which needs a printed checkerboard.

See the [final improvement report](docs/FINAL_IMPROVEMENT_REPORT.md), [portfolio readiness](docs/internal/PORTFOLIO_READINESS.md), [security review](docs/SECURITY_REVIEW.md) and [`docs/COMPLIANCE.md`](docs/COMPLIANCE.md) for a project-by-project check against the course briefs and portfolio guide, including what is not met.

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

Through this portfolio I learned how to build a full computer-vision pipeline from input to result, how to train and evaluate models, how to apply what we covered in lectures to real problems, and how to turn that work into real apps people can use.

**Learning outcomes supported by the measured results**

- Synthetic benchmarks provide reproducible ground truth, but do not establish real-world accuracy. The real face dataset dropped the deepfake result to near chance and the pretrained backbone did not improve it.
- Method selection depends on failure modes: enhancement improved night document scans, while the synthetic parking benchmark showed it can amplify noise and reduce occupancy accuracy.
- Validation needs meaningful comparison metrics: camera calibration's reprojection RMS alone does not establish recovered focal-length accuracy. The medical model's untuned 70.9% accuracy is only just above the held-out always-normal baseline (209/306 = 68.3%) and below its classical baseline (72.2%).
- Shared interfaces, reproducible benchmarks and clearly labeled data provenance make the experiments easier to compare and rerun.

These statements summarize repository evidence.

## Built with

Python · OpenCV · NumPy · scikit-learn · scikit-image · Gradio · MCP. CSE381 Computer Vision, MSA University. MIT licence.
