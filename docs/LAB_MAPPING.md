# The course's 13 labs, mapped to this repository

The portfolio guide builds each milestone from a group of labs: Labs 1–4, 5–9, 10–11 and 12–13. The guide names three
topics for Labs 5–9 (panorama, phone calibration, mini-ISP) but not their lab numbers, and nothing for the other two of
those five labs. Rows marked **inferred** follow the guide's topic order; rows marked **unmapped** need the syllabus. Inside the other
groups too, the lab number given to each topic is this repository's own numbering in the guide's topic order.

| Course lab | Topic (from the guide) | Where it lives here | Kind | Evidence |
|---|---|---|---|---|
| 1 | Filtering, pyramids | `labs/m1_classical_toolkit/lab01_filtering_pyramids.py` | Lab module | `reports/LABS.md`, `tests/test_labs.py` |
| 2 | Canny + Hough lane detector | `labs/m1_classical_toolkit/lab02_canny_hough_lanes.py` (parameter study) and project 2 (the detector) | Lab module + capstone | `reports/LABS.md`, `reports/SCOREBOARD.md` |
| 3 | Harris corner detector from scratch | `labs/m1_classical_toolkit/lab03_harris_from_scratch.py` | Lab module | `reports/LABS.md` |
| 4 | SIFT/ORB matching + ratio-test ablation | `labs/m1_classical_toolkit/lab04_sift_orb_ablation.py` | Lab module | `reports/LABS.md` |
| 5 (inferred) | Panorama stitcher | `projects/m1_classical_toolkit/p03_panorama.py` | Capstone project 3 | `reports/SCOREBOARD.md` |
| 6 (inferred) | Phone camera calibration | `labs/m2_camera_pipeline/lab06_camera_calibration.py`, `scripts/calibrate_camera.py` | Lab module | `reports/LABS.md` (synthetic known camera; no calibration of the owner's phone yet) |
| One of 7–9 (inferred) | Mini-ISP from RAW | `projects/m2_camera_pipeline/p11_isp_demo.py` | Capstone project 11 | `reports/SCOREBOARD.md` |
| The other two of 7–9 | Not named in the guide | No dedicated module. Related capstone work: project 10 (HDR exposure fusion), project 12 (ArUco pose) | Unmapped: check syllabus | — |
| 10 | CIFAR-10 classifiers, CNN from scratch | `labs/m3_deep_vision/lab10_cifar10_cnn.py` | Lab module (needs torch) | `reports/LABS.md`, carried forward from commit `b44365b` |
| 11 | MobileNetV2 transfer learning on flowers | `labs/m3_deep_vision/lab11_transfer_flowers.py`, `space/` (browser demo) | Lab module (needs torch) | `reports/LABS.md`, carried forward from commit `b44365b` |
| 12 | Lucas–Kanade tracking; background subtraction / vehicle counting | `labs/m4_motion_segmentation/lab12_lucas_kanade.py`, `lab12b_background_subtraction.py`, project 16 | Two lab modules + capstone | `reports/LABS.md` |
| 13 | Segmentation methods by IoU/Dice | `labs/m4_motion_segmentation/lab13_segmentation_iou.py` | Lab module | `reports/LABS.md`, table in the milestone 4 README |

So the 13 course labs map to **10 lab modules** (1, 2, 3, 4, 6, 10, 11, 12, 12b, 13) and two capstone projects (3 for the
panorama, 11 for the mini-ISP). Two of Labs 5–9 are unmapped until their topics are confirmed from the syllabus. `python -m labs.run_all` runs the eight light modules;
`--heavy` adds 10 and 11, which download about 520 MB and need `requirements-torch.txt`.

## Milestones

| Milestone | Guide's due week | Folder | Labs | Projects | Demo GIF | Status |
|---|---|---|---|---|---|---|
| 1 Classical Vision Toolkit | 7 | `projects/m1_classical_toolkit`, `labs/m1_classical_toolkit` | 1–4 | 1–6 | yes | Code and README complete; data synthetic |
| 2 Camera & Image Pipeline Suite | 8–9 | `projects/m2_camera_pipeline`, `labs/m2_camera_pipeline` | 5–9 | 7–12 | yes | Code and README complete; data synthetic; no phone calibration |
| 3 Deep Vision | 10–11 | `projects/m3_deep_vision`, `labs/m3_deep_vision` | 10–11 | 13–15, 18 | yes | Real-data results; hosted demo prepared, not published |
| 4 Motion & Segmentation | 13–14 | `projects/m4_motion_segmentation`, `labs/m4_motion_segmentation` | 12–13 | 16–17 | yes | IoU table in README; project 16 has no real clip |

Each milestone README's "What I learned" section is marked **pending owner review**: the guide asks for a personal
reflection that only the owner can write.
