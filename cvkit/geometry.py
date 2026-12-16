"""Homography, rectification, calibration and pose -- Weeks 5-9."""

from __future__ import annotations

import cv2
import numpy as np


def order_corners(pts: np.ndarray) -> np.ndarray:
    """Order 4 points as top-left, top-right, bottom-right, bottom-left."""
    pts = np.asarray(pts, np.float32).reshape(4, 2)
    s = pts.sum(axis=1)
    d = np.diff(pts, axis=1).ravel()
    return np.array([pts[np.argmin(s)], pts[np.argmin(d)],
                     pts[np.argmax(s)], pts[np.argmax(d)]], np.float32)


def rectify(img: np.ndarray, corners: np.ndarray, out_size=None):
    """Warp the quad given by ``corners`` to a front-on rectangle.

    Output size defaults to the quad's own longest edges, which keeps the
    aspect ratio of the physical page instead of forcing a square.
    """
    tl, tr, br, bl = order_corners(corners)
    width = int(max(np.linalg.norm(br - bl), np.linalg.norm(tr - tl)))
    height = int(max(np.linalg.norm(tr - br), np.linalg.norm(tl - bl)))
    w, h = out_size or (max(width, 10), max(height, 10))
    dst = np.array([[0, 0], [w - 1, 0], [w - 1, h - 1], [0, h - 1]], np.float32)
    H = cv2.getPerspectiveTransform(order_corners(corners), dst)
    return cv2.warpPerspective(img, H, (w, h)), H


def homography_ransac(pts1: np.ndarray, pts2: np.ndarray, thresh: float = 4.0):
    """RANSAC homography. Returns ``(H, inlier_mask, inlier_count)``."""
    if len(pts1) < 4:
        return None, None, 0
    H, mask = cv2.findHomography(pts1, pts2, cv2.RANSAC, thresh)
    if H is None:
        return None, None, 0
    return H, mask.ravel().astype(bool), int(mask.sum())


def warp_bounds(shape, H):
    """Where does an image land after H? Returns the transformed corner box."""
    h, w = shape[:2]
    corners = np.array([[0, 0], [w, 0], [w, h], [0, h]], np.float32).reshape(-1, 1, 2)
    return cv2.perspectiveTransform(corners, H).reshape(-1, 2)


def calibrate_from_checkerboards(images, pattern=(9, 6), square_mm: float = 25.0):
    """Zhang calibration over a list of checkerboard images.

    Returns ``(K, dist, rms, n_used)``. ``rms`` is the reprojection error the
    portfolio guide wants quoted in the README.
    """
    objp = np.zeros((pattern[0] * pattern[1], 3), np.float32)
    objp[:, :2] = np.mgrid[0:pattern[0], 0:pattern[1]].T.reshape(-1, 2) * square_mm
    obj_points, img_points, size = [], [], None
    criteria = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 30, 0.001)
    for img in images:
        gray = img if img.ndim == 2 else cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        size = gray.shape[::-1]
        found, corners = cv2.findChessboardCorners(gray, pattern, None)
        if not found:
            continue
        corners = cv2.cornerSubPix(gray, corners, (11, 11), (-1, -1), criteria)
        obj_points.append(objp)
        img_points.append(corners)
    if len(obj_points) < 3:
        return None, None, float("nan"), len(obj_points)
    rms, K, dist, _, _ = cv2.calibrateCamera(obj_points, img_points, size, None, None)
    return K, dist, float(rms), len(obj_points)


def load_calibration(path):
    """Read ``calibration.npz`` from ``scripts/calibrate_camera.py``.

    Returns ``(K, dist, rms)``. ``allow_pickle`` stays off: the file is data, and
    an .npz is an archive that can carry executable pickles.
    """
    z = np.load(path, allow_pickle=False)
    rms = float(z["rms"]) if "rms" in z.files else float("nan")
    return z["K"], z["dist"], rms


def undistort(img: np.ndarray, K, dist) -> np.ndarray:
    """Remove lens distortion, keeping the image size.

    Bay ROIs and ground-plane scales are only meaningful on a rectified frame:
    a straight painted line that the lens bends makes a fixed rectangle cover a
    different patch of tarmac at the edge of frame than at the centre.
    """
    if K is None or dist is None:
        return img
    h, w = img.shape[:2]
    newK, _ = cv2.getOptimalNewCameraMatrix(K, dist, (w, h), 0, (w, h))
    return cv2.undistort(img, K, dist, None, newK)


def ground_scale_from_calibration(K, height_mm: float, pitch_deg: float = 90.0) -> float:
    """Metres per pixel on the ground plane under a camera ``height_mm`` up.

    ``pitch_deg`` is 90 for a straight-down view. For an oblique camera this is
    the scale at the image centre only -- the scale grows with distance up the
    frame, so it is an approximation, and the caller should say so.
    """
    f = float((K[0, 0] + K[1, 1]) / 2.0)
    slant = height_mm / max(np.sin(np.deg2rad(pitch_deg)), 1e-6)
    return float(slant / f) / 1000.0


def default_intrinsics(shape, fov_deg: float = 60.0) -> np.ndarray:
    """A sane K when no checkerboard set is available (documented as such)."""
    h, w = shape[:2]
    f = (w / 2.0) / np.tan(np.deg2rad(fov_deg) / 2.0)
    return np.array([[f, 0, w / 2.0], [0, f, h / 2.0], [0, 0, 1.0]], np.float64)


def mm_per_pixel(K: np.ndarray, plane_distance_mm: float) -> float:
    """Scale factor for a fronto-parallel plane at a known distance.

    Used by the produce sizer: a pixel on that plane spans Z/f millimetres.
    """
    f = float((K[0, 0] + K[1, 1]) / 2.0)
    return plane_distance_mm / f


def scale_from_reference(ref_px: float, ref_mm: float) -> float:
    """The simpler calibration the briefs allow: a known object in-frame."""
    return ref_mm / max(ref_px, 1e-6)


def pose_from_planar_points(obj_pts_mm: np.ndarray, img_pts: np.ndarray,
                            K: np.ndarray, dist=None):
    """solvePnP for a planar marker. Returns ``(rvec, tvec, ok)``."""
    dist = np.zeros(5) if dist is None else dist
    ok, rvec, tvec = cv2.solvePnP(
        obj_pts_mm.astype(np.float64), img_pts.astype(np.float64), K, dist,
        flags=cv2.SOLVEPNP_IPPE if len(obj_pts_mm) == 4 else cv2.SOLVEPNP_ITERATIVE)
    return rvec, tvec, bool(ok)


def project_points(pts_mm: np.ndarray, rvec, tvec, K, dist=None) -> np.ndarray:
    dist = np.zeros(5) if dist is None else dist
    out, _ = cv2.projectPoints(pts_mm.astype(np.float64), rvec, tvec, K, dist)
    return out.reshape(-1, 2)
