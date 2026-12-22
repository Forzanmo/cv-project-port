"""Calibrate a phone camera from photos of a printed checkerboard.

    python scripts/calibrate_camera.py photos/checkerboard/ --cols 9 --rows 6 --square-mm 25 --out calibration.npz

--cols/--rows are INNER corners (a board of 10x7 squares has 9x6 inner corners).
Prints the RMS reprojection error (the number the portfolio guide wants in the
README) and saves K and dist for project 12's `calibration` argument.
"""
import argparse
import glob
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import cv2
import numpy as np

from cvkit import geometry

ap = argparse.ArgumentParser()
ap.add_argument("folder")
ap.add_argument("--cols", type=int, default=9)
ap.add_argument("--rows", type=int, default=6)
ap.add_argument("--square-mm", type=float, default=25.0)
ap.add_argument("--out", default="calibration.npz")
a = ap.parse_args()
if not a.out.endswith(".npz"):
    a.out += ".npz"          # np.savez adds it anyway; report the real name

paths = sorted(p for e in ("jpg", "jpeg", "png") for p in glob.glob(os.path.join(a.folder, f"*.{e}")))
images = [cv2.imread(p) for p in paths]
sizes = {(i.shape[1], i.shape[0]) for i in images if i is not None}
if len(sizes) > 1:
    sys.exit(f"photos have different pixel sizes {sorted(sizes)}; calibrate one size and orientation at a time")
K, dist, rms, used = geometry.calibrate_from_checkerboards([i for i in images if i is not None],
                                                           (a.cols, a.rows), a.square_mm)
if K is None:
    sys.exit(f"only {used} usable images; need at least 3 with the whole board visible")
np.savez(a.out, K=K, dist=dist, rms=rms, size=np.array(sizes.pop()))
print(f"used {used}/{len(images)} images, RMS reprojection error {rms:.3f} px, saved {a.out}")
print("K =\n", np.round(K, 1))
