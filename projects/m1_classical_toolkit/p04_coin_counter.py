"""Project 4 -- Egyptian Currency Coin Counter & Sorter (Tier 1).

Gaussian blur -> HoughCircles -> radius binning calibrated against an in-frame
reference object -> total value. Stretch: a colour check to separate coins whose
diameters are too close for size alone.
"""
from __future__ import annotations

import cv2
import numpy as np

from cvkit import classical, geometry, harsh, synth, viz
from cvkit.registry import Param, Result, register

COIN_MM = synth.EGP_COINS            # piastres -> diameter mm
COLOURS = {25: (170, 120, 90), 50: (200, 160, 95), 100: (155, 155, 160)}  # BGR-ish tone prototypes


def find_reference(img, ref_mm: float = 85.6) -> float | None:
    """Pixel width of the rectangular reference card (largest non-circular blob)."""
    gray = classical.to_gray(img)
    mask = cv2.inRange(cv2.GaussianBlur(img, (5, 5), 0), (115, 90, 60), (175, 135, 105))
    cnts, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not cnts:
        return None
    c = max(cnts, key=cv2.contourArea)
    (_, _), (w, h), _ = cv2.minAreaRect(c)
    return float(max(w, h)) if max(w, h) > 40 else None


def classify(circles, mm_per_px, img, use_colour=False):
    out = []
    for x, y, r in circles:
        d_mm = 2 * r * mm_per_px
        denom = min(COIN_MM, key=lambda k: abs(COIN_MM[k] - d_mm))
        if use_colour:
            patch = img[int(max(y - r / 2, 0)):int(y + r / 2), int(max(x - r / 2, 0)):int(x + r / 2)]
            if patch.size:
                mean = patch.reshape(-1, 3).mean(axis=0)
                close = [k for k in COIN_MM if abs(COIN_MM[k] - d_mm) < 2.4]
                if len(close) > 1:
                    denom = min(close, key=lambda k: np.linalg.norm(mean - np.array(COLOURS[k])))
        out.append((x, y, r, denom, d_mm))
    return out


@register(
    id=4, slug="coin_counter", title="Egyptian Currency Coin Counter & Sorter", tier=1,
    milestone="m1_classical_toolkit",
    problem="Count and value scattered coins from one overhead photo.",
    pipeline="blur -> HoughCircles -> radius bins calibrated on a reference -> total value",
    stretch="Colour check for similar-size denominations",
    harsh_aware=True,
    params=[Param("image", "image", "Overhead coin photo (omit for synthetic)"),
            Param("mm_per_px", "number", "Scale in mm per pixel; measure your reference object's pixel width and divide (skips reference detection, needed for real photos)"),
            Param("use_colour", "boolean", "Colour tie-break for near-equal sizes", default=False),
            Param("condition", "string", "clean|harsh_sun|night|shadow", default="clean"),
            Param("enhance", "boolean", "Apply the harsh-conditions stage", default=False),
            Param("seed", "integer", "Seed", default=0)],
)
def run(image=None, mm_per_px=None, use_colour=False, condition="clean", enhance=False, seed=0) -> Result:
    truth = None
    if image is not None and not isinstance(image, str):
        img = image
    elif image:
        img = cv2.imread(image)
    else:
        img, truth = synth.coin_scene(seed)
    img = harsh.degrade(img, condition, seed)
    work = harsh.enhance(img) if enhance else img

    if mm_per_px is None:
        ref_px = find_reference(work)
        if ref_px is None:
            return Result(metrics={"reference_found": False}, images={"result": work},
                          summary="Reference card not found; pass mm_per_px for real photos.")
        mm_per_px = geometry.scale_from_reference(ref_px, 85.6)
    mm_per_px = float(mm_per_px)
    circles = classical.hough_circles(work, min_r=int(8 / mm_per_px), max_r=int(16 / mm_per_px))
    coins = classify(circles, mm_per_px, work, use_colour)

    counts = {k: 0 for k in COIN_MM}
    vis = work.copy()
    for x, y, r, denom, d in coins:
        counts[denom] += 1
        cv2.circle(vis, (int(x), int(y)), int(r), viz.GREEN, 3)
        cv2.putText(vis, f"{denom / 100:.2f}", (int(x - r / 2), int(y + 5)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 0, 0), 2, cv2.LINE_AA)
    total = round(sum(k * v for k, v in counts.items()) / 100.0, 2)
    metrics = {"coins_found": len(coins), "total_egp": total,
               "counts": {f"{k / 100:.2f}": v for k, v in counts.items()},
               "mm_per_px": round(mm_per_px, 4), "condition": condition, "enhanced": enhance}
    if truth:
        metrics["true_total_egp"] = truth["total_egp"]
        metrics["value_error_egp"] = round(abs(total - truth["total_egp"]), 2)
        metrics["count_correct"] = len(coins) == truth["n_coins"]
    return Result(metrics=metrics, images={"input": img, "result": vis},
                  frames=[img, vis], summary=f"{len(coins)} coins worth EGP {total:.2f}.")
