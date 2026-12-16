# Labs

The thirteen course labs, grouped into the four milestones the *Student Portfolio & GitHub Guide*
defines. The `projects/` tree holds the 18 **capstone** briefs; this tree holds the **lab** work the
guide's milestones are built from.

They are deliberately separate. A lab's job is to show one technique was implemented and *measured*,
usually against a reference implementation or a known ground truth. A project's job is to solve a brief
end to end. Putting teaching exercises on the capstone scoreboard would blur both.

## How to run

```bash
python -m labs.run_all                 # the eight classical labs; no torch needed (~3 min)
python -m labs.run_all --heavy         # adds labs 10 and 11 (torch + ~520 MB of downloads)
python -m labs.run_all --only harris   # one lab, matched by slug
```

Results are written to [`reports/LABS.md`](../reports/LABS.md) and figures to `assets/labs/`. The report is
generated, never hand-edited, so every number in it came from the run that wrote it — with one documented
exception. CI has no torch, so it skips labs 10 and 11, and a plain regeneration deleted their results from the
report on every push. A skipped lab's section is therefore carried forward from the last run that did include it
and marked `_Carried forward from an earlier run_`. Those are the only numbers in the file that did not come from
the run that wrote it, and they say so where they appear.

`pytest tests/test_labs.py` runs the light labs, asserts their headline claims, and checks the carry-forward is
idempotent.

Each lab module exposes `LAB` (its metadata) and `run()` returning a `cvkit.registry.Result` — the same
metrics/images contract the projects use, so the same plotting and reporting code works on both.

## What each lab settles

| Lab | Milestone | Question it answers |
|---|---|---|
| 1 Filtering and pyramids | 1 | Does a hand-built separable Gaussian match OpenCV's, and does a Laplacian pyramid reconstruct what it was built from? |
| 2 Canny + Hough lanes | 1 | Which stage of the classical lane pipeline is actually fragile — Canny, Hough, or the ROI trapezoid? |
| 3 Harris from scratch | 1 | Does a Harris response built from the structure tensor by hand match `cv2.cornerHarris`? |
| 4 SIFT/ORB ratio ablation | 1 | What does Lowe's ratio test buy, and at which threshold? |
| 6 Camera calibration | 2 | Does calibration recover the camera it was given, and how many views does it need? |
| 10 CIFAR-10 CNN from scratch | 3 | How much accuracy comes from convolution itself rather than from parameter count? |
| 11 MobileNetV2 transfer on flowers | 3 | How much does a frozen ImageNet backbone beat training from scratch on a small set? |
| 12 Lucas–Kanade tracking | 4 | How far can a point be tracked, and when does the pyramid start to matter? |
| 12b Background subtraction | 4 | Which background model recovers moving objects — and what happens when one stops? |
| 13 Segmentation by IoU/Dice | 4 | How do Otsu, adaptive, k-means, GrabCut and watershed compare on the same scenes? |

Labs 5, 7, 8 and 9 of the course syllabus (panorama stitching, the mini-ISP, and the geometry around
them) are not duplicated here: they are the substance of capstone projects 3, 10 and 11, which are built
and measured in `projects/`. Lab 6, camera calibration, *is* here because no project calibrates a real
camera — the projects consume a `calibration.npz`, and the lab is what produces and validates one.

## A note on ground truth

Most of these labs generate their own data. That is not a shortcut around real images — it is the only
way several of them can state an error at all:

- Calibration against real photos can only report RMS reprojection error, which measures
  self-consistency. A calibration can fit its own corners to 0.2 px with the focal length 10% wrong.
  Rendering through a *known* camera is what lets lab 6 report the error in the quantity that matters.
- Hand-traced segmentation masks carry a few pixels of slop at every boundary — the same size as the gap
  between two of the five methods in lab 13.
- Lab 12 needs the true position of every tracked point at every frame; a video cannot supply that.

Where real photos add something the generated data cannot, the lab takes them: lab 6's `folder`
argument calibrates from your own checkerboard shots and reports their RMS alongside.
