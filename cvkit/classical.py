"""Weeks 1-6 operators, shared by every Tier-1 project."""

from __future__ import annotations

import cv2
import numpy as np


def to_gray(img: np.ndarray) -> np.ndarray:
    return img if img.ndim == 2 else cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)


def auto_canny(img: np.ndarray, sigma: float = 0.33, blur: int = 5) -> np.ndarray:
    """Canny with thresholds set from the image median -- no magic numbers."""
    gray = to_gray(img)
    if blur:
        gray = cv2.GaussianBlur(gray, (blur, blur), 0)
    med = float(np.median(gray))
    lo = int(max(0, (1.0 - sigma) * med))
    hi = int(min(255, (1.0 + sigma) * med))
    return cv2.Canny(gray, lo, max(hi, lo + 1))


def largest_quad(edges: np.ndarray, min_area_frac: float = 0.05):
    """Largest 4-corner convex contour, as a (4,2) float32 array, or None."""
    contours, _ = cv2.findContours(edges, cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)
    h, w = edges.shape[:2]
    min_area = min_area_frac * h * w
    for cnt in sorted(contours, key=cv2.contourArea, reverse=True):
        if cv2.contourArea(cnt) < min_area:
            break
        peri = cv2.arcLength(cnt, True)
        approx = cv2.approxPolyDP(cnt, 0.02 * peri, True)
        if len(approx) == 4 and cv2.isContourConvex(approx):
            return approx.reshape(4, 2).astype(np.float32)
    return None


def hough_segments(edges: np.ndarray, min_len: int = 40, max_gap: int = 20,
                   threshold: int = 50) -> np.ndarray:
    lines = cv2.HoughLinesP(edges, 1, np.pi / 180, threshold,
                            minLineLength=min_len, maxLineGap=max_gap)
    return np.zeros((0, 4), np.int32) if lines is None else lines.reshape(-1, 4)


def quad_from_hough(edges: np.ndarray):
    """Project 1's stretch goal: corners from the intersection of Hough lines.

    Groups infinite Hough lines into near-horizontal and near-vertical bundles and
    intersects one line from each side. Works when the page border is broken,
    where contour-finding gives up.

    Taking only the single most extreme line per side is what used to put this
    ~50 px out on about a third of pages: one spurious long line -- a desk edge, a
    shadow boundary, a ruled line near the margin -- becomes the extreme, and the
    whole quad follows it. So instead several candidate quads are built, from
    several accumulator thresholds and from the two outermost lines on each side,
    and each is scored by how much of its own border actually lies on an edge
    pixel. The best-supported quad wins; a quad through empty paper scores near
    zero and loses to the real border.

    A small bonus for enclosed area breaks the near-ties, because the competing
    candidate is almost always a *smaller* rectangle cutting across the text block
    or one margin -- the page border is the outermost well-supported rectangle,
    never an inner one. The bonus is deliberately small (``AREA_WEIGHT``): it
    decides between candidates that explain the edges about equally well, and
    never promotes a badly supported quad over a well supported one.
    """
    h, w = edges.shape[:2]
    near = cv2.dilate(edges, np.ones((5, 5), np.uint8), iterations=1)
    best, best_score, best_support = None, 0.0, 0.0
    for frac in (0.45, 0.35, 0.26, 0.18, 0.12):
        for quad in _quad_candidates(edges, max(40, int(frac * max(h, w)))):
            support = _border_support(quad, near)
            area = cv2.contourArea(cv2.convexHull(quad.reshape(-1, 1, 2))) / float(h * w)
            score = support + AREA_WEIGHT * area
            if score > best_score:
                best, best_score, best_support = quad, score, support
    # A real page border lights up most of the band it is drawn in; below this the
    # candidate is a guess, and returning None lets the caller use contours.
    return best if best_support >= 0.35 else None


AREA_WEIGHT = 0.08          # see quad_from_hough: tie-break only, never a veto


def _border_support(quad: np.ndarray, near_edges: np.ndarray, band: int = 5) -> float:
    """Fraction of the quad's own border band that sits on (or beside) an edge."""
    band_mask = np.zeros(near_edges.shape[:2], np.uint8)
    cv2.polylines(band_mask, [quad.astype(np.int32)], True, 255, band)
    total = int(np.count_nonzero(band_mask))
    if total == 0:
        return 0.0
    return float(np.count_nonzero(cv2.bitwise_and(band_mask, near_edges))) / total


def _dedupe_lines(group, rho_tol: float = 12.0, theta_tol: float = 0.09):
    """Collapse lines that are the same page border found twice."""
    kept = []
    for rho, theta in group:
        if not any(abs(rho - r) < rho_tol and abs(theta - t) < theta_tol for r, t in kept):
            kept.append((rho, theta))
    return kept


def _intersect(l1, l2):
    (r1, t1), (r2, t2) = l1, l2
    a = np.array([[np.cos(t1), np.sin(t1)], [np.cos(t2), np.sin(t2)]])
    if abs(np.linalg.det(a)) < 1e-6:
        return None
    return np.linalg.solve(a, np.array([r1, r2]))


def _quad_candidates(edges: np.ndarray, threshold: int, per_side: int = 2):
    """Plausible quads at one accumulator threshold, as (4,2) float32 arrays."""
    h, w = edges.shape[:2]
    lines = cv2.HoughLines(edges, 1, np.pi / 180, threshold)
    if lines is None or len(lines) < 4:
        return []

    vertical, horizontal = [], []
    for rho, theta in lines.reshape(-1, 2):
        # Normalise so theta lies in [0, pi) with rho signed accordingly; then
        # rho is the signed distance of the line from the origin.
        if theta >= np.pi:
            theta -= np.pi
        if theta > np.pi / 2 + np.pi / 4:      # near pi -> same family as near 0
            rho, theta = -rho, theta - np.pi
        if abs(theta) < np.pi / 4:             # normal is horizontal -> image-vertical line
            vertical.append((rho, theta))
        elif abs(theta - np.pi / 2) < np.pi / 4:
            horizontal.append((rho, theta))
    vertical = _dedupe_lines(sorted(vertical, key=lambda rt: rt[0]))
    horizontal = _dedupe_lines(sorted(horizontal, key=lambda rt: rt[0]))
    if len(vertical) < 2 or len(horizontal) < 2:
        return []

    k = min(per_side, len(vertical) // 2 or 1, len(horizontal) // 2 or 1)
    lefts, rights = vertical[:k], vertical[-k:]
    tops, bottoms = horizontal[:k], horizontal[-k:]

    out = []
    for left in lefts:
        for right in rights:
            for top in tops:
                for bottom in bottoms:
                    if left is right or top is bottom:
                        continue
                    pts = [_intersect(v, hl) for v in (left, right) for hl in (top, bottom)]
                    if any(p is None for p in pts):
                        continue
                    quad = np.array(pts, np.float32)
                    # Reject nonsense: the quad must stay near the frame and cover real area.
                    margin = 0.25 * max(h, w)
                    if (quad[:, 0].min() < -margin or quad[:, 0].max() > w + margin
                            or quad[:, 1].min() < -margin or quad[:, 1].max() > h + margin):
                        continue
                    hull = cv2.convexHull(quad.reshape(-1, 1, 2))
                    if cv2.contourArea(hull) < 0.05 * h * w:
                        continue
                    out.append(quad)
    return out


def harris_corners(img: np.ndarray, k: float = 0.04, block: int = 2,
                   ksize: int = 3, quality: float = 0.01) -> np.ndarray:
    """Harris response thresholded to (N,2) corner coordinates."""
    gray = np.float32(to_gray(img))
    resp = cv2.cornerHarris(gray, block, ksize, k)
    ys, xs = np.where(resp > quality * resp.max())
    return np.stack([xs, ys], axis=1)


def match_features(img1: np.ndarray, img2: np.ndarray, detector: str = "SIFT",
                   ratio: float = 0.75):
    """Detect, describe and match with Lowe's ratio test.

    Returns ``(kp1, kp2, good_matches, n_raw)`` so a project can report the
    ratio-test ablation the course asks for.
    """
    if detector.upper() == "SIFT":
        det = cv2.SIFT_create()
        norm = cv2.NORM_L2
    else:
        det = cv2.ORB_create(4000)
        norm = cv2.NORM_HAMMING
    kp1, des1 = det.detectAndCompute(to_gray(img1), None)
    kp2, des2 = det.detectAndCompute(to_gray(img2), None)
    if des1 is None or des2 is None or len(kp1) < 2 or len(kp2) < 2:
        return kp1 or [], kp2 or [], [], 0
    matcher = cv2.BFMatcher(norm)
    pairs = matcher.knnMatch(des1, des2, k=2)
    good = [m for m, n in (p for p in pairs if len(p) == 2) if m.distance < ratio * n.distance]
    return kp1, kp2, good, len(pairs)


def hough_circles(img: np.ndarray, min_r: int = 10, max_r: int = 120,
                  min_dist: int | None = None) -> np.ndarray:
    """(N,3) array of (x, y, r). Blur first, as the coin brief specifies."""
    gray = cv2.GaussianBlur(to_gray(img), (9, 9), 2)
    circles = cv2.HoughCircles(
        gray, cv2.HOUGH_GRADIENT, dp=1.2,
        minDist=min_dist or max(12, int(min_r * 1.6)),
        param1=120, param2=30, minRadius=min_r, maxRadius=max_r)
    if circles is None:
        return np.zeros((0, 3), np.float32)
    return circles.reshape(-1, 3).astype(np.float32)


def clean_mask(mask: np.ndarray, open_k: int = 3, close_k: int = 7,
               iterations: int = 1) -> np.ndarray:
    """Morphological cleanup for any binary mask (Week 13 recipe)."""
    if open_k:
        ko = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (open_k, open_k))
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, ko, iterations=iterations)
    if close_k:
        kc = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (close_k, close_k))
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kc, iterations=iterations)
    return mask


def otsu(img: np.ndarray, invert: bool = False) -> np.ndarray:
    flag = cv2.THRESH_BINARY_INV if invert else cv2.THRESH_BINARY
    _, m = cv2.threshold(to_gray(img), 0, 255, flag | cv2.THRESH_OTSU)
    return m


# --------------------------------------------------------------------------- #
# Face detection (project 15's "face detection/cropping" stage)
# --------------------------------------------------------------------------- #

_FACE_CASCADE = None


def face_cascade() -> "cv2.CascadeClassifier":
    """OpenCV's shipped frontal-face Haar cascade, loaded once."""
    global _FACE_CASCADE
    if _FACE_CASCADE is None:
        path = cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
        cascade = cv2.CascadeClassifier(path)
        if cascade.empty():
            raise RuntimeError(f"could not load the Haar cascade at {path}")
        _FACE_CASCADE = cascade
    return _FACE_CASCADE


def detect_faces(img: np.ndarray, min_frac: float = 0.15, scale: float = 1.1,
                 neighbours: int = 4) -> np.ndarray:
    """Face boxes as an (N, 4) array of ``x, y, w, h``. Empty when none are found.

    ``min_frac`` is the smallest face as a fraction of the shorter image side; on
    an already-cropped portrait the face fills most of the frame, so a large
    minimum throws away the texture false-positives this cascade is prone to.
    """
    gray = cv2.equalizeHist(to_gray(img))
    m = max(int(min_frac * min(gray.shape[:2])), 20)
    boxes = face_cascade().detectMultiScale(gray, scaleFactor=scale,
                                            minNeighbors=neighbours, minSize=(m, m))
    return np.asarray(boxes, dtype=np.int32).reshape(-1, 4)


def crop_largest_face(img: np.ndarray, margin: float = 0.18, size=None):
    """``(crop, found)``: the largest detected face with a margin, else the frame.

    Returning the whole frame when nothing is found keeps a dataset of
    already-cropped faces usable -- the caller reports the detection rate instead
    of silently dropping the images the cascade missed.
    """
    boxes = detect_faces(img)
    found = len(boxes) > 0
    if found:
        x, y, w, h = max(boxes, key=lambda b: int(b[2]) * int(b[3]))
        mx, my = int(margin * w), int(margin * h)
        H, W = img.shape[:2]
        out = img[max(0, y - my):min(H, y + h + my), max(0, x - mx):min(W, x + w + mx)]
        if out.size == 0:
            out, found = img, False
    else:
        out = img
    if size is not None:
        out = cv2.resize(out, size, interpolation=cv2.INTER_AREA)
    return out, found
