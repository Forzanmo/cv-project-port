"""Lab 6 -- phone camera calibration (Zhang's method), checked against truth.

Question. Does the calibration pipeline recover the camera it was given, and how
many views does it need before it does?

Method. Render a checkerboard from many viewpoints through a *known* K and known
distortion, run ``geometry.calibrate_from_checkerboards`` on the renders, and
compare the recovered focal length and principal point against the truth. Then
repeat with 3, 5, 8 and 15 views to see where the estimate settles.

Why render instead of print. With real photos the only number you can report is
the RMS reprojection error -- and RMS is a measure of *self-consistency*, not of
accuracy: a calibration can fit its own corners to 0.2 px and still have the focal
length 10% wrong. Rendering through a known K is the only way to state the error
in the quantity that matters. Point ``--folder`` at real checkerboard photos and
the lab reports RMS for those as well, with the truth comparison left blank
because there is none.
"""
from __future__ import annotations

import glob
import os

import cv2
import numpy as np

from cvkit import geometry, viz
from cvkit.registry import Result
from labs import Lab

LAB = Lab(number=6, slug="camera_calibration", title="Phone camera calibration (Zhang)",
          milestone="m2_camera_pipeline",
          question="Does calibration recover the camera it was given, and how many views does it need?",
          method="checkerboard rendered through a known K and distortion; recovered focal length and principal point compared against truth; view count swept 3-15",
          headline="focal_length_error_pct")

PATTERN = (9, 6)          # inner corners
SQUARE_MM = 25.0
IMAGE_SIZE = (960, 720)   # w, h


def true_camera(size=IMAGE_SIZE):
    """The camera the renders are taken with: a plausible phone, mild barrel."""
    w, h = size
    K = np.array([[0.92 * w, 0, 0.503 * w],
                  [0, 0.92 * w, 0.497 * h],
                  [0, 0, 1.0]], np.float64)
    dist = np.array([-0.18, 0.045, 0.0008, -0.0005, 0.0], np.float64)
    return K, dist


def board_points(pattern=PATTERN, square_mm=SQUARE_MM) -> np.ndarray:
    """The board's inner corners in board coordinates, z = 0."""
    objp = np.zeros((pattern[0] * pattern[1], 3), np.float64)
    objp[:, :2] = np.mgrid[0:pattern[0], 0:pattern[1]].T.reshape(-1, 2) * square_mm
    return objp


def render_board(rvec, tvec, K, dist, pattern=PATTERN, square_mm=SQUARE_MM,
                 size=IMAGE_SIZE) -> np.ndarray:
    """Draw the checkerboard as seen from one pose.

    Each square is projected as a quad and filled, so the rendered corners sit
    exactly where the true camera puts them -- including the distortion, which is
    the part the calibration has to undo.
    """
    w, h = size
    img = np.full((h, w, 3), 235, np.uint8)
    cols, rows = pattern[0] + 1, pattern[1] + 1
    for r in range(rows):
        for c in range(cols):
            if (r + c) % 2:
                continue
            quad = np.array([[c, r, 0], [c + 1, r, 0], [c + 1, r + 1, 0], [c, r + 1, 0]],
                            np.float64) * square_mm
            pts, _ = cv2.projectPoints(quad, rvec, tvec, K, dist)
            cv2.fillConvexPoly(img, pts.reshape(-1, 2).astype(np.int32), (18, 18, 20), cv2.LINE_AA)
    return img


def render_views(n: int, seed: int = 0):
    """``n`` checkerboard views from varied, plausible handheld poses."""
    K, dist = true_camera()
    rng = np.random.default_rng(seed)
    images = []
    # A spread of tilts is what makes Zhang's method well conditioned: views that
    # are all fronto-parallel leave the focal length and the distance degenerate,
    # which is the classic reason a calibration "converges" to a wrong f.
    for i in range(n):
        ang = rng.uniform(-0.45, 0.45, 3)
        ang[2] = rng.uniform(-0.25, 0.25)
        rvec = ang.reshape(3, 1)
        tvec = np.array([[rng.uniform(-60, 10)], [rng.uniform(-45, 10)],
                         [rng.uniform(430, 700)]], np.float64)
        images.append(render_board(rvec, tvec, K, dist))
    return images


def compare(K_found, K_true) -> dict:
    f_found = float((K_found[0, 0] + K_found[1, 1]) / 2)
    f_true = float((K_true[0, 0] + K_true[1, 1]) / 2)
    return {
        "focal_length_px_true": round(f_true, 1),
        "focal_length_px_found": round(f_found, 1),
        "focal_length_error_pct": round(100 * abs(f_found - f_true) / f_true, 2),
        "principal_point_error_px": round(float(np.hypot(K_found[0, 2] - K_true[0, 2],
                                                         K_found[1, 2] - K_true[1, 2])), 2),
    }


def run(n_views: int = 15, folder: str | None = None, seed: int = 0) -> Result:
    K_true, dist_true = true_camera()
    images = render_views(n_views, seed)
    K, dist, rms, used = geometry.calibrate_from_checkerboards(images, PATTERN, SQUARE_MM)
    if K is None:
        raise RuntimeError(f"calibration failed: only {used}/{n_views} renders gave corners")

    metrics = {
        "pattern_inner_corners": list(PATTERN), "square_mm": SQUARE_MM,
        "views_rendered": n_views, "views_used": used,
        "rms_reprojection_error_px": round(rms, 3),
        **compare(K, K_true),
        "distortion_k1_true": float(dist_true[0]), "distortion_k1_found": round(float(dist[0, 0] if dist.ndim > 1 else dist[0]), 4),
    }

    # How many views are enough? The number the guide wants quoted is RMS, but RMS
    # barely moves with view count while the focal-length error does -- which is
    # the point of running the sweep at all.
    sweep = []
    for n in (3, 5, 8, 15):
        if n > n_views:
            continue
        Kn, _, rms_n, used_n = geometry.calibrate_from_checkerboards(images[:n], PATTERN, SQUARE_MM)
        if Kn is None:
            sweep.append({"views": n, "rms_px": None, "focal_length_error_pct": None})
            continue
        sweep.append({"views": n, "views_used": used_n, "rms_px": round(rms_n, 3),
                      "focal_length_error_pct": compare(Kn, K_true)["focal_length_error_pct"]})
    metrics["view_count_sweep"] = sweep

    if folder:
        paths = sorted(p for e in ("jpg", "jpeg", "png")
                       for p in glob.glob(os.path.join(folder, f"*.{e}")))
        real = [im for im in (cv2.imread(p) for p in paths) if im is not None]
        Kr, _, rms_r, used_r = geometry.calibrate_from_checkerboards(real, PATTERN, SQUARE_MM)
        metrics["real_photos"] = {
            "folder": folder, "images": len(real), "images_used": used_r,
            "rms_reprojection_error_px": None if Kr is None else round(rms_r, 3),
            "focal_length_px": None if Kr is None else round(float((Kr[0, 0] + Kr[1, 1]) / 2), 1),
            "note": "no ground-truth K for real photos, so only RMS is reported",
        }

    frames = [viz.label(images[i], f"view {i + 1}") for i in range(min(4, len(images)))]
    und = geometry.undistort(images[0], K, dist)
    frames.append(viz.label(und, "view 1, undistorted with the recovered K"))
    return Result(metrics=metrics, images={"panel": viz.grid(frames, cols=3),
                                           "undistorted": und},
                  frames=frames,
                  summary=f"RMS reprojection error {metrics['rms_reprojection_error_px']} px over "
                          f"{used} views; recovered focal length is "
                          f"{metrics['focal_length_error_pct']}% off the true one and the principal "
                          f"point {metrics['principal_point_error_px']} px off.")
