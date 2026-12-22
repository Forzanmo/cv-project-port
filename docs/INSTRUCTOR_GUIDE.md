# Instructor guide

CSE381 Computer Vision, MSA University. For Prof. Ghada Abdelhady and Eng. Youmna Ahmed. This page is the shortest way through the
repository. **Status: submission snapshot
`v1.1.0-submission`, with some requirements still open.** They are listed at the end.

## In five minutes

1. Open the [live demo](https://static-publish.vercel.app). Small browser versions of projects 1, 4, 5, 7 and 11 and
   Lab 11's flower classifier run there; the other projects show recorded results. Its table compares all 18 with their briefs.
2. Read [Results on real data](../README.md#results-on-real-data) and the "Data limitations" box above it.
3. Open one milestone README from the table below.

## Run it

Python 3.13. No dataset is needed: without one, each project uses a generated scene and says so. If you received the ZIP, unpack it, open the
`egypt-vision-lab` folder and start at `pip install`.

```bash
git clone https://github.com/Forzanmo/cv-project-port
cd cv-project-port
pip install -r requirements.txt
python app.py                   # all 18 projects in one local page
python -m labs.run_all          # the eight labs that need no training
```

`pytest` runs the whole test suite; with the other checks it takes about 13 minutes on a GitHub runner.

## Where each milestone is

| Milestone in the guide | README | Labs | Projects |
|---|---|---|---|
| 1. Classical Vision Toolkit | [m1](../projects/m1_classical_toolkit/README.md) | 1, 2, 3, 4 | 1 to 6 |
| 2. Camera & Image Pipeline Suite | [m2](../projects/m2_camera_pipeline/README.md) | 6; the panorama is project 3 and the mini-ISP is project 11 | 7 to 12 |
| 3. Deep Vision | [m3](../projects/m3_deep_vision/README.md) | 10, 11 | 13, 14, 15, 18 |
| 4. Motion & Segmentation | [m4](../projects/m4_motion_segmentation/README.md) | 12, 12b, 13 | 16, 17 |

The guide does not name the topics of two of Labs 5 to 9, so they have no module. Details: [`LAB_MAPPING.md`](LAB_MAPPING.md).

## Results, with their limits

| Project | Result | Limit |
|---|---|---|
| 13 Leaf disease | 85.3% against 41.1% for the baseline, 38 classes | Small 32x32 public images, no local leaves |
| 14 Arabic OCR | 87.1% of single letters; 47.5% of words composed from separate letters | **0.1%** on real joined handwriting. A separate word reader, trained on real handwriting, reads **57.0%** of unseen words |
| 15 Deepfake | 55.1% with the project's pipeline; 60.0% balanced accuracy with artefact features | Weak. Chance is 50% |
| 16 Vehicle counter | 12 counted, 4 true, on a public car-park clip | Over-counts. No junction clip yet |
| 17 Crowd density | Mean count error 30.8 against 68.5 | One public dataset |
| 18 Medical | Finds 90.7% of abnormal images, 65.1% of normal ones | A teaching prototype, not for diagnosis |
| 7 Parking | 80.5% of 891 public annotated bays | Aerial stills, not a clip over time |
| 2 Lanes | Both lines found in 96.5% and 72.3% of frames | Public daytime clips without ground truth |
| 1, 3 to 6, 8 to 12 | Pipelines run and are tested | Generated scenes only |

## How the numbers are backed

- GitHub Actions repeats the tests, all 18 projects, eight labs and a check of the README's numbers on every push.
- [`FINAL_SUBMISSION_AUDIT.md`](FINAL_SUBMISSION_AUDIT.md) checks every requirement and gives a self-assessment. It is not a grade.
- [`DATASET_REGISTER.md`](DATASET_REGISTER.md) lists sources, licences and hashes. No dataset is in the repository.
- An AI assistant (Claude) helped write code and documents; the commit history shows it.

## Still open

- Named in the guide: calibration of a real phone, a RAW photo for the mini-ISP, whether one repository is accepted, and two lab topics.
- Named in the briefs: own photos or clips for projects 1, 3, 4, 5, 6, 8, 9, 10 and 12, and a junction clip for project 16.

The full list is [`REMAINING_ACTIONS.md`](REMAINING_ACTIONS.md); the changes in this version are in [`RELEASE_NOTES.md`](RELEASE_NOTES.md).
