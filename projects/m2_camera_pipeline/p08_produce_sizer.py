"""Project 8 -- Photogrammetric Fruit & Produce Sizer (Tier 2).

Calibration -> plane with a reference object -> segment produce (Otsu/GrabCut)
-> back-project to millimetres. Stretch done: ripeness grade by colour.
"""
from __future__ import annotations

import cv2
import numpy as np

from cvkit import classical, geometry, harsh, synth, viz
from cvkit.registry import Param, Result, register


def segment_produce(img):
    """GrabCut seeded from Otsu on saturation -- fruit is saturated, the card is not."""
    sat = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)[..., 1]
    seed = cv2.threshold(cv2.GaussianBlur(sat, (7, 7), 0), 0, 255, cv2.THRESH_BINARY | cv2.THRESH_OTSU)[1]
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


def find_card(img):
    mask = cv2.inRange(img, (110, 85, 55), (175, 140, 110))
    cnts, _ = cv2.findContours(classical.clean_mask(mask, 3, 9), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not cnts:
        return None
    (_, _), (w, h), _ = cv2.minAreaRect(max(cnts, key=cv2.contourArea))
    return max(w, h)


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
            Param("mm_per_px", "number", "Scale in mm per pixel (skips card detection; needed for real photos)"),
            Param("condition", "string", "clean|harsh_sun|night|shadow", default="clean"),
            Param("enhance", "boolean", "Apply the harsh-conditions stage", default=False),
            Param("seed", "integer", "Seed", default=0)],
)
def run(image=None, reference_mm=85.6, mm_per_px=None, condition="clean", enhance=False, seed=0) -> Result:
    truth = None
    if image:
        img = cv2.imread(image)
    else:
        rng = np.random.default_rng(seed)
        img, truth = synth.produce_photo(seed, diameter_mm=float(rng.uniform(48, 78)))
    img = harsh.degrade(img, condition, seed)
    work = harsh.enhance(img, "light") if enhance else img

    ref_px = find_card(work) if mm_per_px is None else 1.0
    mask = segment_produce(work)
    if ref_px is None or mask is None:
        return Result(metrics={"measured": False}, images={"result": work},
                      summary="Could not measure (card or fruit not found; pass mm_per_px for real photos).")
    scale = float(mm_per_px) if mm_per_px is not None else geometry.scale_from_reference(ref_px, reference_mm)
    cnts, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    c = max(cnts, key=cv2.contourArea)
    (_, _), (rw, rh), _ = cv2.minAreaRect(c)
    diam_mm = float(np.sqrt(4 * cv2.contourArea(c) / np.pi) * scale)
    grade, hue = ripeness(work, mask)
    metrics = {"diameter_mm": round(diam_mm, 1), "ripeness": grade, "median_hue": hue,
               "mm_per_px": round(scale, 4), "condition": condition, "enhanced": enhance}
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
