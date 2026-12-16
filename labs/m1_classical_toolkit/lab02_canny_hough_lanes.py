"""Lab 2 -- Canny + Hough lane detection, as a parameter study.

Question. Which stage of the classical lane pipeline is actually fragile: the
Canny thresholds, the Hough accumulator threshold, or the ROI trapezoid?

Method. Hold the clip fixed (a dashcam-style clip whose true lane centre is known
for every frame) and sweep one stage at a time, scoring each setting by how often
both lane lines are found and by the error on the lane centre in pixels. Repeated
on a day clip and a night clip.

Project 2 ships one tuned setting of this pipeline. The lab's job is the part a
finished project hides: showing which knob the result depends on. The answer here
is that the ROI trapezoid dominates -- Canny and Hough tolerate a wide band of
settings, and a horizon in the wrong place fails no matter what they are set to,
which is exactly the failure a real dashcam on a different car would hit first.
"""
from __future__ import annotations

import cv2
import numpy as np

from cvkit import classical, synth, viz
from cvkit.registry import Result
from labs import Lab
from projects.m1_classical_toolkit.p02_lane_detector import LaneTracker, fit_lane, roi_mask

LAB = Lab(number=2, slug="canny_hough_lanes", title="Canny + Hough lane detection parameter study",
          milestone="m1_classical_toolkit",
          question="Which stage of the classical lane pipeline is actually fragile?",
          method="sweep Canny sigma, Hough threshold and ROI top fraction independently; score by detection rate and lane-centre error",
          headline="most_sensitive_stage")

CANNY_SIGMAS = (0.15, 0.25, 0.33, 0.45, 0.60)
# Centred on what project 2 actually ships: int(h * 0.05), which is 27 at this
# clip's height. A sweep that never visits the working setting measures nothing.
HOUGH_THRESHOLDS = (12, 20, 27, 40, 60)
ROI_TOPS = (0.30, 0.38, 0.45, 0.52, 0.60)


def detect(frame, sigma: float, hough_threshold: int, top_frac: float):
    """One frame through the pipeline at the given settings -> lane centre or None.

    Minimum segment length and gap stay tied to the frame height, as project 2
    has them: they are not the knobs under study, and freezing them in pixels
    would make the sweep depend on the clip's resolution.
    """
    h = frame.shape[0]
    edges = classical.auto_canny(frame, sigma=sigma)
    mask, _ = roi_mask(frame.shape, top_frac)
    edges = cv2.bitwise_and(edges, mask)
    segs = classical.hough_segments(edges, min_len=int(h * 0.06), max_gap=int(h * 0.04),
                                    threshold=hough_threshold)
    left, right = fit_lane(segs, h, int(h * top_frac))
    if left is None or right is None:
        return None
    # Each side is a line x = m*y + b; the lane centre is where the two sit at the
    # bottom row of the frame, which is what project 2 reports too.
    y = h - 1
    return (left[0] * y + left[1] + right[0] * y + right[1]) / 2.0


def score(frames, centres, sigma, hough_threshold, top_frac) -> dict:
    """Detection rate and mean centre error over a clip at one setting."""
    found, errors = 0, []
    for frame, true_cx in zip(frames, centres):
        cx = detect(frame, sigma, hough_threshold, top_frac)
        if cx is not None:
            found += 1
            errors.append(abs(cx - true_cx))
    return {"detected_pct": round(100 * found / max(len(frames), 1), 1),
            "mean_centre_error_px": round(float(np.mean(errors)), 1) if errors else None}


def _sweep(frames, centres, axis: str) -> list[dict]:
    rows = []
    for value in {"canny_sigma": CANNY_SIGMAS, "hough_threshold": HOUGH_THRESHOLDS,
                  "roi_top_frac": ROI_TOPS}[axis]:
        kwargs = {"sigma": 0.40, "hough_threshold": 27, "top_frac": 0.45}   # project 2's settings
        kwargs[{"canny_sigma": "sigma", "hough_threshold": "hough_threshold",
                "roi_top_frac": "top_frac"}[axis]] = value
        rows.append({axis: value, **score(frames, centres, **kwargs)})
    return rows


def _spread(rows, axis) -> float:
    """How much the detection rate moves across one stage's whole sweep."""
    rates = [r["detected_pct"] for r in rows]
    return round(max(rates) - min(rates), 1)


def run(n_frames: int = 16, seed: int = 0) -> Result:
    metrics: dict = {"frames_per_clip": n_frames}
    spreads = {}
    for label, night in (("day", False), ("night", True)):
        frames, centres = synth.road_frames(n_frames, seed=seed, night=night)[:2]
        for axis in ("canny_sigma", "hough_threshold", "roi_top_frac"):
            rows = _sweep(frames, centres, axis)
            metrics[f"{label}_{axis}_sweep"] = rows
            spreads.setdefault(axis, []).append(_spread(rows, axis))
    # The stage whose sweep moves the detection rate most is the fragile one.
    sensitivity = {a: round(float(np.mean(v)), 1) for a, v in spreads.items()}
    metrics["detection_rate_spread_pct"] = sensitivity
    metrics["most_sensitive_stage"] = max(sensitivity, key=sensitivity.get)

    frames, centres = synth.road_frames(n_frames, seed=seed)[:2]
    tracker = LaneTracker()
    vis = []
    for frame in frames[:6]:
        h = frame.shape[0]
        edges = classical.auto_canny(frame, sigma=0.40)
        mask, poly = roi_mask(frame.shape, 0.45)
        masked = cv2.bitwise_and(edges, mask)
        segs = classical.hough_segments(masked, int(h * 0.06), int(h * 0.04), 27)
        shown = viz.draw_segments(frame.copy(), segs, viz.YELLOW, 3)
        cv2.polylines(shown, poly, True, viz.GREEN, 2)
        vis.append(viz.label(shown, f"{len(segs)} Hough segments in ROI"))
    return Result(metrics=metrics, images={"panel": viz.grid(vis[:4], cols=2)}, frames=vis,
                  summary=f"Detection-rate spread across each sweep: {sensitivity}; the "
                          f"{metrics['most_sensitive_stage']} dominates.")
