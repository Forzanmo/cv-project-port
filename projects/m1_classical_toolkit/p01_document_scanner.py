"""Project 1 -- Automatic Document & ID Scanner (Tier 1).

Canny -> contour corners -> homography -> warpPerspective -> adaptive threshold.
Stretch goal: corners from Hough-line intersections when contours fail, and
batch processing of a folder into one searchable-style PDF.

Ground truth: the synthetic scene knows where it put the page, so "did we find
the page" is measured as mean corner error in pixels, not eyeballed.
"""

from __future__ import annotations

import glob
import os

import cv2
import numpy as np

from cvkit import classical, geometry, harsh, synth, viz
from cvkit.geometry import order_corners
from cvkit.registry import Param, Result, register


def find_page(img: np.ndarray, use_hough: bool = False):
    """Return ``(corners, method)``. Falls back from contours to Hough lines."""
    edges = classical.auto_canny(img)
    edges = cv2.dilate(edges, np.ones((3, 3), np.uint8), iterations=1)
    if not use_hough:
        quad = classical.largest_quad(edges)
        if quad is not None:
            return quad, "contour"
    quad = classical.quad_from_hough(edges)
    if quad is not None:
        return quad, "hough"
    quad = classical.largest_quad(edges)
    return (quad, "contour") if quad is not None else (None, "none")


def scan(img: np.ndarray, use_hough: bool = False, block: int = 25, C: int = 12):
    """Rectify the page and give it the flat 'scanned' look."""
    corners, method = find_page(img, use_hough)
    if corners is None:
        return None, None, None, "none"
    flat, H = geometry.rectify(img, corners)
    gray = cv2.cvtColor(flat, cv2.COLOR_BGR2GRAY)
    gray = cv2.GaussianBlur(gray, (3, 3), 0)
    scanned = cv2.adaptiveThreshold(gray, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
                                    cv2.THRESH_BINARY, block | 1, C)
    return corners, flat, scanned, method


def corner_error(found: np.ndarray, truth: np.ndarray) -> float:
    a, b = order_corners(found), order_corners(truth)
    return float(np.mean(np.linalg.norm(a - b, axis=1)))


def batch_to_pdf(folder: str, out_pdf: str) -> dict:
    """Stretch goal: every photo in a folder -> one multi-page PDF."""
    paths = sorted(p for ext in ("jpg", "jpeg", "png")
                   for p in glob.glob(os.path.join(folder, f"*.{ext}")))
    pages, failed = [], []
    for p in paths:
        img = cv2.imread(p)
        if img is None:
            failed.append(p)
            continue
        _, _, scanned, _ = scan(img)
        if scanned is None:
            failed.append(p)
            continue
        pages.append(cv2.cvtColor(scanned, cv2.COLOR_GRAY2RGB))
    if pages:
        from PIL import Image

        os.makedirs(os.path.dirname(out_pdf) or ".", exist_ok=True)
        imgs = [Image.fromarray(p) for p in pages]
        imgs[0].save(out_pdf, save_all=True, append_images=imgs[1:])
    return {"pages": len(pages), "failed": len(failed), "pdf": out_pdf if pages else ""}


@register(
    id=1,
    slug="document_scanner",
    title="Automatic Document & ID Scanner",
    tier=1,
    milestone="m1_classical_toolkit",
    problem="Turn an angled phone photo of a page or ID into a flat, rectified scan.",
    pipeline="Canny -> contour/Hough corners -> homography -> warpPerspective -> adaptive threshold",
    stretch="Hough-intersection auto-corners; batch a folder into one PDF",
    harsh_aware=True,
    params=[
        Param("image", "image", "Photo of a document taken at an angle"),
        Param("use_hough", "boolean", "Find corners by Hough-line intersection instead of contours", default=False),
        Param("condition", "string", "Simulated lighting: clean|harsh_sun|night|shadow", default="clean"),
        Param("enhance", "boolean", "Apply the harsh-conditions preprocessing stage", default=False),
        Param("seed", "integer", "Seed for the synthetic fallback scene", default=0),
    ],
)
def run(image: str | np.ndarray | None = None, use_hough: bool = False,
        condition: str = "clean", enhance: bool = False, seed: int = 0) -> Result:
    truth = None
    if isinstance(image, np.ndarray):
        img = image
    elif image:
        img = cv2.imread(image)
        if img is None:
            raise FileNotFoundError(image)
    else:
        img, truth = synth.document_photo(seed)

    pristine = img.copy()
    if condition != "clean":
        img = harsh.degrade(img, condition, seed)
    working = harsh.enhance(img, "full") if enhance else img

    corners, flat, scanned, method = scan(working, use_hough)
    metrics = {"page_found": corners is not None, "corner_method": method,
               "condition": condition, "enhanced": enhance}

    if corners is None:
        panel = viz.label(img, "page not found", color=viz.RED)
        return Result(metrics=metrics, images={"input": img, "result": panel},
                      summary="No page detected.")

    if truth is not None:
        err = corner_error(corners, truth)
        metrics["corner_error_px"] = round(err, 2)
        metrics["corner_error_pct_of_width"] = round(100 * err / img.shape[1], 2)
    metrics["output_size"] = f"{scanned.shape[1]}x{scanned.shape[0]}"
    metrics["ink_coverage_pct"] = round(float((scanned < 128).mean()) * 100, 2)

    # Readability of the scan, not just whether the page was found: compare the
    # thresholded ink against the same page scanned under clean light. This is
    # the number the robustness benchmark reports, because a page can be located
    # perfectly and still come out unreadable.
    if condition == "clean":
        metrics["ink_iou_vs_clean"] = 1.0       # identical to its own reference by definition
    else:
        _, _, reference, _ = scan(pristine, use_hough)
        if reference is not None:
            ref = cv2.resize(reference, (scanned.shape[1], scanned.shape[0]),
                             interpolation=cv2.INTER_NEAREST)
            from cvkit.metrics import iou as _iou
            metrics["ink_iou_vs_clean"] = round(_iou(scanned < 128, ref < 128), 4)

    detected = viz.draw_quad(working, corners)
    panel = viz.grid([viz.label(img, f"input ({condition})"),
                      viz.label(detected, f"corners via {method}"),
                      viz.label(flat, "rectified"),
                      viz.label(scanned, "scanned")], cols=2)
    frames = [viz.label(img, "1. input"), viz.label(detected, "2. corners"),
              viz.label(flat, "3. homography"), viz.label(scanned, "4. threshold")]
    return Result(
        metrics=metrics,
        images={"input": img, "corners": detected, "rectified": flat,
                "scanned": scanned, "panel": panel},
        frames=[f for f in frames for _ in range(4)],
        summary=(f"Page found by {method}"
                 + (f", mean corner error {metrics['corner_error_px']} px" if truth is not None else "")
                 + f"; output {metrics['output_size']}."))
