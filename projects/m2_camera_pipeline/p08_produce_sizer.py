"""Project 8 -- Photogrammetric Fruit & Produce Sizer (Tier 2).

Calibration -> plane with a reference object -> segment produce (Otsu/GrabCut)
-> back-project to millimetres. Stretch done: ripeness grade by colour.
"""
from __future__ import annotations

import cv2
import numpy as np

from cvkit import classical, geometry, harsh, synth, viz
from cvkit.registry import Param, Result, register


def segment_produce(img, exclude=None):
    """GrabCut seeded from Otsu on saturation. ``exclude`` is the card's corners:
    a coloured card can be as saturated as the fruit, so its area is removed first."""
    sat = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)[..., 1]
    seed = cv2.threshold(cv2.GaussianBlur(sat, (7, 7), 0), 0, 255, cv2.THRESH_BINARY | cv2.THRESH_OTSU)[1]
    if exclude is not None:
        keep_out = np.zeros_like(seed)
        cv2.fillConvexPoly(keep_out, np.asarray(exclude, np.int32), 255)
        seed[cv2.dilate(keep_out, np.ones((15, 15), np.uint8)) > 0] = 0
    seed = classical.clean_mask(seed, 5, 15)
    cnts, _ = cv2.findContours(seed, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not cnts:
        return None
    big = max(cnts, key=cv2.contourArea)
    x, y, w, h = cv2.boundingRect(big)
    mask = np.zeros(img.shape[:2], np.uint8)
    rect = (max(x - 4, 0), max(y - 4, 0), w + 8, h + 8)
    bg, fg = np.zeros((1, 65), np.float64), np.zeros((1, 65), np.float64)
    cv2.grabCut(img, mask, rect, bg, fg, 3, cv2.GC_INIT_WITH_RECT)
    return np.where((mask == 1) | (mask == 3), 255, 0).astype(np.uint8)


CARD_ASPECT = 85.6 / 53.98          # ISO/IEC 7810 ID-1: bank, student and ID cards


def find_card(img, aspect=CARD_ASPECT, aspect_tol=0.12, min_area_frac=0.004):
    """Find the reference card and check that it really is one.

    Returns ``(corners, info)``. ``corners`` is None when no candidate passes, and
    ``info["rejected"]`` then says why, so a wrong reference (a phone, a book, a
    half-hidden card) is refused instead of silently giving a wrong scale.
    """
    mask = cv2.inRange(img, (110, 85, 55), (175, 140, 110))
    cnts, _ = cv2.findContours(classical.clean_mask(mask, 3, 9), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not cnts:
        return None, {"rejected": "no card-coloured region found"}
    c = max(cnts, key=cv2.contourArea)
    rect = cv2.minAreaRect(c)
    (_, _), (w, h), _ = rect
    long_px, short_px = max(w, h), max(min(w, h), 1e-6)
    info = {"card_long_px": round(float(long_px), 1), "card_short_px": round(float(short_px), 1),
            "card_aspect": round(float(long_px / short_px), 3),
            "card_rectangularity": round(float(cv2.contourArea(c) / max(w * h, 1e-6)), 3)}
    if long_px * short_px < min_area_frac * img.shape[0] * img.shape[1]:
        info["rejected"] = "candidate too small to be the reference card"
    elif abs(info["card_aspect"] / aspect - 1) > aspect_tol:
        info["rejected"] = (f"candidate aspect {info['card_aspect']} is not a card's "
                            f"{aspect:.3f} (partly hidden, or not a card)")
    elif info["card_rectangularity"] < 0.85:
        info["rejected"] = "candidate is not rectangular enough to be the card"
    if "rejected" in info:
        return None, info
    return geometry.order_corners(cv2.boxPoints(rect)), info


def card_homography(corners, reference_mm, aspect=CARD_ASPECT):
    """Homography from image pixels to millimetres on the table plane.

    The card's four corners are matched to its known size, which corrects for a
    camera that is not straight above the table (the back-projection step).
    """
    tl, tr, br, bl = corners
    w_px = np.linalg.norm(tr - tl)
    h_px = np.linalg.norm(bl - tl)
    long_mm, short_mm = reference_mm, reference_mm / aspect
    w_mm, h_mm = (long_mm, short_mm) if w_px >= h_px else (short_mm, long_mm)
    dst = np.array([[0, 0], [w_mm, 0], [w_mm, h_mm], [0, h_mm]], np.float32)
    return cv2.getPerspectiveTransform(np.asarray(corners, np.float32), dst)


def ripeness(img, mask):
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
    hue = hsv[..., 0][mask > 0]
    h = float(np.median(hue)) if hue.size else 0
    h = h if h < 90 else h - 180            # wrap reds
    grade = "ripe" if h < 8 else "turning" if h < 25 else "unripe"
    return grade, round(h, 1)


@register(
    id=8, slug="produce_sizer", title="Photogrammetric Fruit & Produce Sizer", tier=2,
    milestone="m2_camera_pipeline",
    problem="Measure real-world produce size from one photo with a reference card.",
    pipeline="reference scale -> Otsu/GrabCut segmentation -> pixel-to-mm back-projection",
    stretch="Ripeness grade by colour",
    harsh_aware=True,
    params=[Param("image", "image", "Photo of produce next to an 85.6 mm card (omit for synthetic)"),
            Param("reference_mm", "number", "Real length of the reference card edge", default=85.6),
            Param("mm_per_px", "number", "Scale in mm per pixel (skips card detection)"),
            Param("calibration", "string", "calibration.npz from scripts/calibrate_camera.py, to undistort first"),
            Param("condition", "string", "clean|harsh_sun|night|shadow", default="clean"),
            Param("enhance", "boolean", "Apply the harsh-conditions stage", default=False),
            Param("seed", "integer", "Seed", default=0)],
)
def run(image=None, reference_mm=85.6, mm_per_px=None, calibration=None, condition="clean",
        enhance=False, seed=0) -> Result:
    if reference_mm is None or float(reference_mm) <= 0:
        raise ValueError("reference_mm must be a positive length in millimetres")
    if mm_per_px is not None and float(mm_per_px) <= 0:
        raise ValueError("mm_per_px must be positive")
    truth = None
    if image is not None:
        img = cv2.imread(str(image)) if isinstance(image, str) else np.asarray(image)
        if img is None:
            raise FileNotFoundError(f"could not read image {image}")
    else:
        rng = np.random.default_rng(seed)
        img, truth = synth.produce_photo(seed, diameter_mm=float(rng.uniform(48, 78)))
    rms = None
    if calibration:
        K, dist, rms = geometry.load_calibration(calibration)
        img = geometry.undistort(img, K, dist)
    img = harsh.degrade(img, condition, seed)
    work = harsh.enhance(img, "light") if enhance else img

    card, card_info = (None, {}) if mm_per_px is not None else find_card(work)
    mask = segment_produce(work, card)
    if (mm_per_px is None and card is None) or mask is None:
        why = card_info.get("rejected", "fruit not found") if mask is not None else "fruit not found"
        return Result(metrics={"measured": False, "reason": why, **card_info}, images={"result": work},
                      summary=f"Could not measure: {why}. Pass mm_per_px if there is no card in view.")
    cnts, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    c = max(cnts, key=cv2.contourArea)
    if mm_per_px is not None:
        scale = float(mm_per_px)
        diam_mm = float(np.sqrt(4 * cv2.contourArea(c) / np.pi) * scale)
        method = "fixed mm_per_px"
    else:
        H = card_homography(card, float(reference_mm))
        plane = cv2.perspectiveTransform(c.reshape(-1, 1, 2).astype(np.float32), H)
        area_mm2 = float(cv2.contourArea(plane))
        diam_mm = float(np.sqrt(4 * area_mm2 / np.pi))
        scale = float(reference_mm) / card_info["card_long_px"]
        method = "card homography (table-plane back-projection)"
    grade, hue = ripeness(work, mask)
    metrics = {"measured": True, "diameter_mm": round(diam_mm, 1), "ripeness": grade, "median_hue": hue,
               "mm_per_px": round(scale, 4), "scale_method": method,
               "undistorted": bool(calibration), "calibration_rms_px": rms,
               "condition": condition, "enhanced": enhance, "is_real_data": truth is None,
               "limitation": "diameter is the outline projected onto the table plane; "
                             "a tall fruit's outline sits above the plane and reads slightly large",
               **card_info}
    if truth:
        metrics["true_diameter_mm"] = truth["diameter_mm"]
        metrics["abs_error_mm"] = round(abs(diam_mm - truth["diameter_mm"]), 2)
        metrics["pct_error"] = round(100 * abs(diam_mm - truth["diameter_mm"]) / truth["diameter_mm"], 2)
    vis = work.copy()
    cv2.drawContours(vis, [c], -1, viz.GREEN, 3)
    vis = viz.label(vis, f"{diam_mm:.1f} mm  ({grade})", (14, 30), viz.YELLOW, 0.8)
    return Result(metrics=metrics, images={"input": img, "mask": mask, "result": vis},
                  frames=[img, cv2.cvtColor(mask, cv2.COLOR_GRAY2BGR), vis],
                  summary=f"Diameter {diam_mm:.1f} mm, {grade}.")
