"""Lab 3 -- the Harris corner detector, written from scratch.

Question. Does a Harris detector built from the structure tensor by hand find the
same corners as ``cv2.cornerHarris``?

Method. Build it in the order the derivation goes -- image gradients, the three
products that make the structure tensor, a Gaussian window over each, then
``det(M) - k*trace(M)^2`` -- and compare the response map against OpenCV's by
correlation, and the peak locations by how many match within a few pixels.

A correlation on the response map is the honest test. Comparing corner *counts*
would pass even if the two detectors fired in completely different places, and
comparing images by eye passes almost anything.

The window matters more than the formula. ``cv2.cornerHarris`` sums the structure
tensor over a *box* of ``blockSize`` pixels; the textbook derivation uses a
Gaussian. Both windows are run here. The box version is the like-for-like check
and correlates almost perfectly, which is what proves the implementation correct;
the Gaussian version is the better detector and correlates less, which is the
lab's actual finding rather than a bug.
"""
from __future__ import annotations

import cv2
import numpy as np

from cvkit import synth, viz
from cvkit.registry import Result
from labs import Lab

LAB = Lab(number=3, slug="harris_from_scratch", title="Harris corner detector from scratch",
          milestone="m1_classical_toolkit",
          question="Does a hand-built Harris response match cv2.cornerHarris?",
          method="structure tensor by hand -> det - k*trace^2; response correlated against OpenCV, peaks matched within 3 px",
          headline="response_correlation")


def harris_response(gray: np.ndarray, k: float = 0.04, sigma: float = 1.5,
                    aperture: int = 3, window: str = "gaussian",
                    block: int = 3) -> np.ndarray:
    """``det(M) - k*trace(M)^2`` for the Gaussian-windowed structure tensor M.

    M = [[Ix^2, IxIy], [IxIy, Iy^2]] smoothed. The smoothing is what turns a
    per-pixel product into a *window* statistic -- without it every edge pixel
    looks like a corner, because a single pixel cannot tell a line from a bend.
    """
    g = gray.astype(np.float32)
    ix = cv2.Sobel(g, cv2.CV_32F, 1, 0, ksize=aperture)
    iy = cv2.Sobel(g, cv2.CV_32F, 0, 1, ksize=aperture)
    if window == "box":                     # what cv2.cornerHarris actually does
        def win(x):
            return cv2.boxFilter(x, -1, (block, block), normalize=False,
                                 borderType=cv2.BORDER_REFLECT_101)
    else:
        def win(x):
            return cv2.GaussianBlur(x, (0, 0), sigma)
    ixx, iyy, ixy = win(ix * ix), win(iy * iy), win(ix * iy)
    det = ixx * iyy - ixy * ixy
    trace = ixx + iyy
    return det - k * trace * trace


def peaks(response: np.ndarray, quality: float = 0.02, min_distance: int = 5) -> np.ndarray:
    """Non-maximum suppression: keep local maxima above ``quality`` of the peak."""
    thresh = quality * float(response.max())
    size = 2 * min_distance + 1
    local_max = cv2.dilate(response, np.ones((size, size), np.uint8))
    ys, xs = np.where((response >= local_max) & (response > thresh))
    return np.stack([xs, ys], axis=1)


def match_rate(a: np.ndarray, b: np.ndarray, tol: float = 3.0) -> float:
    """Fraction of ``a`` with a point of ``b`` within ``tol`` pixels."""
    if len(a) == 0 or len(b) == 0:
        return 0.0
    d = np.linalg.norm(a[:, None, :].astype(np.float32) - b[None, :, :].astype(np.float32), axis=2)
    return float((d.min(axis=1) <= tol).mean())


def run(k: float = 0.04, sigma: float = 1.5, seed: int = 0) -> Result:
    # A photographed bubble sheet: black corner squares and a grid of bubbles, so
    # there are many unambiguous corners and plenty of pure edges to reject.
    img, _, _, _ = synth.bubble_sheet(seed)
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

    mine = harris_response(gray, k, sigma, window="gaussian")
    mine_box = harris_response(gray, k, sigma, window="box", block=3)
    theirs = cv2.cornerHarris(gray.astype(np.float32), blockSize=3, ksize=3, k=k)

    def unit(x):
        x = x - x.mean()
        return x / (np.linalg.norm(x) + 1e-12)

    def corr_with_opencv(x):
        return float(np.dot(unit(x).ravel(), unit(theirs).ravel()))

    corr_box = corr_with_opencv(mine_box)
    corr = corr_with_opencv(mine)
    p_mine, p_theirs = peaks(mine), peaks(theirs)

    metrics = {
        "k": k, "window_sigma": sigma,
        # The like-for-like check: same window as OpenCV, so this is the one that
        # says whether the from-scratch maths is right.
        "response_correlation_box_window": round(corr_box, 4),
        "implementation_verified": bool(corr_box > 0.99),
        # The textbook version with a Gaussian window: a different (better)
        # detector, so a lower correlation here is expected, not a defect.
        "response_correlation": round(corr, 4),
        "corners_mine": int(len(p_mine)), "corners_opencv": int(len(p_theirs)),
        "peak_match_rate_mine_in_opencv": round(match_rate(p_mine, p_theirs), 3),
        "peak_match_rate_opencv_in_mine": round(match_rate(p_theirs, p_mine), 3),
    }
    vis = img.copy()
    for x, y in p_mine:
        cv2.circle(vis, (int(x), int(y)), 4, viz.GREEN, 1, cv2.LINE_AA)
    heat = viz.heatmap(cv2.resize(np.maximum(mine, 0), (img.shape[1] // 2, img.shape[0] // 2)),
                       size=(img.shape[1], img.shape[0]))
    frames = [viz.label(img, "input"), viz.label(heat, "my Harris response"),
              viz.label(vis, f"{len(p_mine)} corners")]
    return Result(metrics=metrics,
                  images={"response": heat, "corners": vis, "panel": viz.grid(frames, cols=3)},
                  frames=frames,
                  summary=f"Hand-built Harris with OpenCV's box window correlates {corr_box:.4f} with "
                          f"cv2.cornerHarris (so the maths is right); with the textbook Gaussian window "
                          f"{corr:.3f}; "
                          f"{metrics['peak_match_rate_mine_in_opencv']:.0%} of my {len(p_mine)} corners "
                          f"land within 3 px of one of OpenCV's {len(p_theirs)}.")
