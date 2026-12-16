"""Project 7 -- Smart Parking Occupancy Counter (Tier 2).

One-time calibration -> bay ROIs -> MOG2 background model *and* edge-density per
bay -> occupancy classification -> temporal smoothing. Stretch done:
occupancy-rate-over-time chart.

Two cues, both measured
-----------------------
``edge``  edge density inside the bay. Reliable for a car that was already parked
          when the clip started, because it needs no history.
``mog2``  MOG2 background subtraction. Catches arrivals and departures sharply,
          but a car that sits still long enough is absorbed into the background,
          so on a long clip it under-reports the bays that never change.

Neither is good enough alone, which is why the metrics report the accuracy of
each cue and of the fused decision rather than only the headline number.
"""
from __future__ import annotations

import cv2
import numpy as np

from cvkit import classical, geometry, harsh, synth, viz
from cvkit.registry import Param, Result, register


def bay_edge_density(frame, box):
    x, y, w, h = box
    roi = frame[y:y + h, x:x + w]
    edges = classical.auto_canny(roi, sigma=0.33)
    return float(edges.mean() / 255.0)


def bay_foreground(mask, box):
    """Fraction of the bay that MOG2 calls foreground."""
    x, y, w, h = box
    roi = mask[y:y + h, x:x + w]
    return float((roi > 127).mean()) if roi.size else 0.0


def mog2_history(frames, boxes, history_frac: float = 0.6, var_threshold: float = 24.0):
    """Per-bay foreground fraction for every frame, as a (T, B) array.

    The model is primed on the first pass so the opening frames are not all
    foreground, then applied with a slow learning rate so a car that parks stays
    visible for a while instead of melting into the background immediately.
    """
    sub = cv2.createBackgroundSubtractorMOG2(
        history=max(int(history_frac * len(frames)), 2), varThreshold=var_threshold,
        detectShadows=True)
    for f in frames:                                  # prime the model
        sub.apply(f, learningRate=-1)
    out = np.zeros((len(frames), len(boxes)))
    for t, f in enumerate(frames):
        mask = sub.apply(f, learningRate=0.001)
        mask = classical.clean_mask((mask == 255).astype(np.uint8) * 255)
        out[t] = [bay_foreground(mask, b) for b in boxes]
    return out


def _auto_threshold(values):
    """Midpoint between the quiet and the busy end of a cue's own range."""
    lo, hi = np.percentile(values, 20), np.percentile(values, 80)
    return float((lo + hi) / 2.0)


def occupancy_chart(rates, width=640, height=240):
    img = np.full((height, width, 3), 28, np.uint8)
    if len(rates) > 1:
        pts = [(int(10 + i * (width - 20) / (len(rates) - 1)), int(height - 20 - r * (height - 40)))
               for i, r in enumerate(rates)]
        cv2.polylines(img, [np.array(pts, np.int32)], False, viz.GREEN, 3, cv2.LINE_AA)
    cv2.putText(img, "occupancy rate over time", (12, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.6, viz.WHITE, 1, cv2.LINE_AA)
    return img


@register(
    id=7, slug="parking_occupancy", title="Smart Parking Occupancy Counter", tier=2,
    milestone="m2_camera_pipeline",
    problem="Report which marked bays are occupied from one fixed camera.",
    pipeline="bay ROIs -> edge density (+MOG2) per bay -> classify -> temporal smoothing",
    stretch="Occupancy-rate chart over the clip",
    harsh_aware=True,
    params=[Param("video", "string", "Fixed-camera clip (omit for synthetic)"),
            Param("bays", "string", "Bay boxes as 'x,y,w,h;x,y,w,h;...' in pixels (required with a real clip)"),
            Param("calibration", "string", "Path to calibration.npz from scripts/calibrate_camera.py; undistorts every frame before the bay ROIs are read"),
            Param("cue", "string", "edge|mog2|both -- which occupancy cue decides", default="both"),
            Param("max_frames", "integer", "Frames to sample from a real clip", default=40),
            Param("condition", "string", "clean|harsh_sun|night|shadow", default="clean"),
            Param("enhance", "boolean", "Apply the harsh-conditions stage", default=False),
            Param("seed", "integer", "Seed", default=0)],
)
def run(video=None, bays=None, calibration=None, cue="both", max_frames=40,
        condition="clean", enhance=False, seed=0) -> Result:
    truth = None
    if video:
        if not bays:
            raise ValueError("bays is required with a real clip: 'x,y,w,h;x,y,w,h;...'")
        boxes = [tuple(int(v) for v in b.split(",")) for b in bays.split(";")]
        cap, raw = cv2.VideoCapture(video), []
        while True:
            ok, f = cap.read()
            if not ok:
                break
            raw.append(f)
        cap.release()
        if not raw:
            raise FileNotFoundError(video)
        step = max(len(raw) // max_frames, 1)
        frames = raw[::step][:max_frames]
    else:
        frames, boxes, truth = synth.parking_clip(30, 8, seed)
    frames = [harsh.degrade(f, condition, seed + i) for i, f in enumerate(frames)]
    if enhance:
        frames = [harsh.enhance(f) for f in frames]

    # One-time calibration: rectify every frame once, before any ROI is read, so
    # the bay boxes refer to straight tarmac rather than to lens-bent tarmac.
    cal_rms = None
    if calibration:
        K, dist, cal_rms = geometry.load_calibration(calibration)
        frames = [geometry.undistort(f, K, dist) for f in frames]

    # Both cues are computed every run, whichever one decides: comparing them is
    # the point, and the edge pass is cheap next to MOG2.
    edge_hist = np.zeros((len(frames), len(boxes)))
    for t, f in enumerate(frames):
        edge_hist[t] = [bay_edge_density(f, b) for b in boxes]
    mog_hist = mog2_history(frames, boxes)

    def smooth(hist):
        return np.array([np.convolve(hist[:, b], np.ones(3) / 3, mode="same")
                         for b in range(len(boxes))]).T

    # Thresholds come from each cue's own distribution over the clip, so nothing
    # is hard-coded to this camera or this lighting.
    edge_s, mog_s = smooth(edge_hist), smooth(mog_hist)
    edge_pred = edge_s > _auto_threshold(edge_hist)
    mog_pred = mog_s > max(_auto_threshold(mog_hist), 0.02)
    # Fused: MOG2 only overrides where it is confident there is motion-born
    # evidence, because its silence on a long-parked car means nothing.
    both_pred = edge_pred | mog_pred
    pred = {"edge": edge_pred, "mog2": mog_pred, "both": both_pred}.get(cue, both_pred)

    truth_a = np.array(truth) if truth is not None else None
    acc = float((pred == truth_a).mean()) if truth_a is not None else None
    rates = pred.mean(axis=1).tolist()

    last = frames[-1].copy()
    for b, occ in zip(boxes, pred[-1]):
        x, y, w, h = b
        cv2.rectangle(last, (x, y), (x + w, y + h), viz.RED if occ else viz.GREEN, 3)
    chart = occupancy_chart(rates)
    vis = []
    for t in range(0, len(frames), 2):
        f = frames[t].copy()
        for b, occ in zip(boxes, pred[t]):
            x, y, w, h = b
            cv2.rectangle(f, (x, y), (x + w, y + h), viz.RED if occ else viz.GREEN, 3)
        vis.append(viz.label(f, f"occupied {int(pred[t].sum())}/{len(boxes)}"))
    metrics = {"bays": len(boxes), "final_occupied": int(pred[-1].sum()),
               "mean_occupancy_pct": round(100 * float(np.mean(rates)), 1),
               "cue": cue, "cues_available": ["edge density", "MOG2 background subtraction"],
               "calibrated": bool(calibration), "calibration_rms_px": cal_rms,
               "condition": condition, "enhanced": enhance}
    if truth_a is not None:
        metrics["per_bay_accuracy_pct"] = round(100 * acc, 2)
        metrics["true_final_occupied"] = int(truth_a[-1].sum())
        # Per-cue accuracy, so the README can be specific about what MOG2 bought.
        metrics["accuracy_pct_by_cue"] = {
            "edge": round(100 * float((edge_pred == truth_a).mean()), 2),
            "mog2": round(100 * float((mog_pred == truth_a).mean()), 2),
            "both": round(100 * float((both_pred == truth_a).mean()), 2)}
    summary = (f"Per-bay accuracy {metrics['per_bay_accuracy_pct']}%." if truth_a is not None
               else f"{metrics['final_occupied']}/{len(boxes)} bays occupied in the last frame.")
    return Result(metrics=metrics, images={"result": last, "chart": chart}, frames=vis, summary=summary)
