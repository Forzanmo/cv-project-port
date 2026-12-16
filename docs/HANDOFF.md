# Handoff: everything still left, in order

Written so you can follow it yourself, or paste the whole file into Codex or Claude Code and say
*"do the tasks in this file that don't need my phone or my accounts, and tell me what's left."*

Repo: https://github.com/Forzanmo/cv-project-port  |  Status per requirement: [`COMPLIANCE.md`](COMPLIANCE.md)

**Setup used by every task below**

```bash
git clone https://github.com/Forzanmo/cv-project-port && cd cv-project-port
python -m venv .venv && source .venv/bin/activate      # Windows: .venv\Scripts\activate
pip install -r requirements.txt
pytest                                                  # should pass (~2 min)
```

Python 3.13 is what the pinned versions were tested on. Run a project from Python like this
(`run` returns `.summary`, `.metrics`, `.images`, `.frames`):

```python
from cvkit import registry
registry.load_all()
r = registry.get(1).run(image="my_photos/page1.jpg")
print(r.summary); print(r.metrics)
```

After any task, regenerate the numbers: `python -m reports.benchmark 2` (CI scoreboard, synthetic) and
`python scripts/real_data_results.py` (real-data results, written to `reports/REAL_DATA_RESULTS.md`).
Commit and push; CI re-runs everything.

---

## Part A. Things only you can do (accounts, a phone, your own words)

### A1. Edit the "What I learned" paragraphs  (portfolio guide: README "what I learned")
Five paragraphs are drafted in `README.md` and the four `projects/*/README.md`, marked with an HTML comment.
Rewrite each in your own voice. Keep the real numbers; change anything that isn't true for you.

### A2. Deploy the Hugging Face Space  (guide, Milestone 3: "Gradio demo on Hugging Face Spaces")
1. Make a free account at https://huggingface.co/join.
2. Create a **write** token at https://huggingface.co/settings/tokens.
3. `pip install huggingface_hub`
4. `HF_TOKEN=hf_xxx python scripts/deploy_space.py <your-hf-username>/egypt-vision-lab`
   (Windows PowerShell: `$env:HF_TOKEN="hf_xxx"; python scripts/deploy_space.py <user>/egypt-vision-lab`)
5. Open the printed URL, wait for the build, click through a few tabs, and put the link at the top of `README.md`.
The upload script has not been run (Hugging Face is blocked where I worked). If it errors, paste the error to Claude Code.

### A3. LinkedIn post  (guide: "short LinkedIn post, 2-3 sentences + demo GIF")
Use a GIF from `assets/` (for example `p01_document_scanner.gif` or `p16_vehicle_counter.gif`). Draft to edit:

> Finished my computer vision capstone: 18 projects, one repo, with an AI-agent interface (MCP) so an assistant can run
> any of them, and CI that re-measures every result on each push. Biggest lesson: my synthetic deepfake test scored 100%
> and the real data scored 58%, so I report which numbers are real. Code: github.com/Forzanmo/cv-project-port

### A4. Check the assessment wording  (the biggest risk)
The portfolio guide describes four milestones made of **lab work** (Labs 1-4, 5-9, 10-11, 12-13). This repo holds the
**capstone projects** grouped into those four names. If your marker grades the lab milestones, you also need the lab content
listed in Part C. Look at your assessment sheet or ask the TA (Eng. Youmna Ahmed) which applies.

---

## Part B. Real photos and clips  (catalog: every Tier 1 and 2 brief says "self-captured")

All of these currently pass only on generated scenes. Capture once, drop the files in `my_data/` (git-ignored by
adding it to `.gitignore`; do not commit personal photos), run, and note the real numbers in the milestone README.
General rules: lock exposure and focus if your phone allows, shoot landscape, avoid your own shadow, and keep
originals. **Do not photograph your real national ID; make a mock card.**

| # | Capture | Run | Source requirement |
|---|---|---|---|
| 1 | 30-50 photos of a page or mock ID at varied angles and lighting, on a darker table, whole page in frame | `registry.get(1).run(image="p.jpg")`; whole folder to PDF: `from projects.m1_classical_toolkit.p01_document_scanner import batch_to_pdf; batch_to_pdf("my_data/docs","out.pdf")` | Brief 1 data + stretch |
| 2 | 10-20 s forward-facing dashcam clips, one day and one night | `registry.get(2).run(video="clip.mp4")`. The road region is a fixed trapezoid (`top_frac=0.45` in `p02_lane_detector.py`); adjust if your horizon differs | Brief 2 data + "day/night" stretch |
| 3 | 3-5 overlapping photos (about 40% overlap), pivoting on the spot, locked exposure | `registry.get(3).run(folder="my_data/pano")` | Brief 3 data |
| 4 | Overhead photo of coins on plain light paper, **plus a bank card (85.6 mm wide)** | measure the card's width in pixels in any image viewer, then `run(image="c.jpg", mm_per_px=85.6/<card_px>, use_colour=True)`. **Check the coin diameters** in `cvkit/synth.py` (`EGP_COINS`, in mm) against your actual coins with a ruler and edit them; the colour prototypes there are also guesses | Brief 4 data + stretch |
| 5 | Print `assets/bubble_sheet_blank.png` (regenerate with `python scripts/make_bubble_sheet.py`), have 10-20 people fill it, photograph each with all four black corner squares visible | `registry.get(5).run(folder="my_data/sheets", answer_key="0,2,1,3,...")` (10 digits, 0=A, 1=B, 2=C, 3=D) | Brief 5 data + item analysis |
| 6 | A court photo from the stands | click the 4 corners (top-left, top-right, bottom-right, bottom-left) in an image editor, then `run(image="court.jpg", corners="x,y;x,y;x,y;x,y", player_x=.., player_y=..)`. Automatic detection assumes an orange floor and will fail on other courts | Brief 6 data + stretch |
| 7 | 30-60 s from a fixed window overlooking a car park | read each bay's `x,y,w,h` in pixels from a screenshot (Paint, GIMP, or https://www.photopea.com), then `run(video="car.mp4", bays="x,y,w,h;x,y,w,h;...")` | Brief 7 data + occupancy chart |
| 8 | Fruit on a **white/grey** sheet next to a bank card (fruit must be more colourful than the card) | `run(image="f.jpg", mm_per_px=85.6/<card_px>)`. The ripeness rule treats hue near red as ripe; edit `ripeness()` for dates or other fruit | Brief 8 data + stretch |
| 9 | A mock ID/luggage tag in harsh mixed sun and shadow | `run(image="id.jpg", run_ocr=True, expected_text="exact text on the card")`; OCR needs Tesseract (https://github.com/tesseract-ocr/tesseract, then `pip install pytesseract`) or `pip install easyocr`. **This is the one stretch goal never run** | Brief 9 stretch |
| 10 | 3-5 shots of a high-contrast outdoor scene at known exposure steps on a tripod (phone Pro mode, or exposure bracketing) | `run(folder="my_data/hdr", stops="-2,0,2")`, files sorted darkest to brightest | Brief 10 data |
| 11 | Any photo; the code simulates a RAW-like Bayer frame from it. For true RAW (DNG), add `rawpy` (https://pypi.org/project/rawpy/) and read it in place of `simulate_bayer` | `run(image="photo.jpg")` | Brief 11 data |
| 12 | Print ArUco markers (dictionary **4x4**, IDs 0, 1, 2, size **60 mm**) from https://chev.me/arucogen/ ; film them for 10-20 s | first calibrate (A below), then `run(video="ar.mp4", calibration="calibration.npz", marker_mm=60)` | Brief 12 data + stretch |

**Camera calibration** (briefs 8, 12, and the guide's Lab 6-9 milestone). Print a checkerboard
(https://docs.opencv.org/4.x/pattern.png or https://calib.io/pages/camera-calibration-pattern-generator), stick it on a flat board,
take 10-20 photos from different angles with the whole board visible, then:

```bash
python scripts/calibrate_camera.py photos/checkerboard --cols <inner corners across> --rows <inner corners down> --square-mm <printed square size> --out calibration.npz
```

Inner corners = squares minus one in each direction. It prints the RMS reprojection error; put that number in the
Milestone 2 README (the guide's own example is "RMS reprojection error: 0.41 px").

---

## Part C. Brief requirements still missing  (needs code; good for Codex or Claude Code)

### C1. Run a real pretrained backbone  (briefs 13, 14, 15, 16, 18: "transfer-learned CNN")
No project has ever run this; every "learned" number so far uses classical features.
```bash
pip install -r requirements-torch.txt        # CPU is fine; see https://pytorch.org/get-started/locally/ for GPU builds
export CVKIT_BACKBONE=torch                  # PowerShell: $env:CVKIT_BACKBONE="torch"
python scripts/real_data_results.py
```
It downloads MobileNetV3 weights through `timm` (https://github.com/huggingface/pytorch-image-models) on first use, so it
needs internet. **Check the output's `learned_method`: it must say `mobilenetv3_small_100 (frozen, ImageNet)`.** If it still says
"classical colour+LBP+HOG", the torch path failed silently and fell back (`cvkit/learn.py: extract_features`); fix the error.
Expected effect: project 15 should rise well above 58%. Then update the README caveats and `docs/COMPLIANCE.md`.

### C2. Real medical data  (brief 18 + severity stretch goal)
`pip install medmnist` (included in `requirements-torch.txt`), then
`python -c "from cvkit import registry; registry.load_all(); r=registry.get(18).run(); print(r.metrics['data_source'], r.metrics['by_severity'])"`.
It downloads RetinaMNIST (5 severity grades) from Zenodo; see https://medmnist.com. If the host is blocked, download
`retinamnist.npz` from that site and put it in `data/`. **Never run on real data yet**, so expect to debug.

### C3. Face detection step  (brief 15: "face detection/cropping")
The Yonsei dataset is already cropped, so no detector runs. Add a crop step with OpenCV's Haar cascade
(`cv2.CascadeClassifier(cv2.data.haarcascades + "haarcascade_frontalface_default.xml")`) in `p15_deepfake.py`, or say plainly in
the README that the dataset is pre-cropped. Also the brief names FaceForensics++ (needs an access form) and the code uses the
Yonsei real-and-fake set instead: https://www.kaggle.com/datasets/ciplab/real-and-fake-face-detection.

### C4. Lightweight CNN density model  (brief 17)
Currently ridge regression on hand-made features: MAE ~66 on ShanghaiTech B scenes of ~116 people. Replace `cell_features` +
`Ridge` in `p17_crowd_density.py` with a small CNN or a frozen-backbone regression head (reuse `cvkit/learn.py`). Data is already in
`data/shanghaitech/` (source: https://www.kaggle.com/datasets/tthien/shanghaitech).

### C5. Smaller gaps
- **Brief 6:** drive the template match from the detected Hough lines, not only the colour-segmented court.
- **Brief 7:** add MOG2 background subtraction alongside edge density, and a one-time camera calibration for the bay ROIs.
- **Brief 11:** replace the gallery in `app.py` with a stage slider for project 11 (`gr.Slider` over `result.frames`); compare against a real phone JPEG.
- **Brief 16:** speed uses a fixed 0.06 m/px; derive the scale from the calibration in `calibration.npz`.
- **Brief 17:** compute the rate of increase on a real video, not on ordered stills.
- **Brief 1:** Hough-corner fallback is ~50 px off on 2 of 6 synthetic pages; tighten `quad_from_hough` in `cvkit/classical.py`.

### C6. The guide's lab milestones  (only if A4 says they are graded)
From the portfolio guide, none of this is in the repo: Harris detector from scratch, SIFT/ORB ratio-test ablation,
Canny+Hough lane lab, camera calibration lab (partly covered by `scripts/calibrate_camera.py`), CIFAR-10 CNN from scratch,
MobileNetV2 transfer learning on flowers, Lucas-Kanade tracking, background subtraction, segmentation methods with an IoU/Dice
table (`cvkit/metrics.py` already has IoU and Dice). Each lab goes in its milestone folder with its own README per the
guide's repository checklist.

---

## Part D. Final checks before you submit

1. `pytest` passes and the CI badge/run on GitHub is green: https://github.com/Forzanmo/cv-project-port/actions
2. Every README number was produced by a run you can point to (`reports/SCOREBOARD.md`, `reports/REAL_DATA_RESULTS.md`).
3. Nothing in the repo is a secret or a personal photo (`git status`, `git ls-files | head -100`).
4. Re-read `docs/COMPLIANCE.md`, update each status you changed, and keep any that are still "Partly" visible: examiners respect an honest gap more than an overstated claim.

## Source documents
- `CSE381 Capstone Portfolio Project Catalog`: the 18 briefs (project files in this workspace)
- `CSE381 Student Portfolio and GitHub Guide`: the repository checklist, README template, four milestones
