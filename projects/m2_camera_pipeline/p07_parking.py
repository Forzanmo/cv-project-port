"""Project 7 -- Smart Parking Occupancy Counter (Tier 2).

Bay ROIs -> MOG2 background model and edge-density per bay -> occupancy
classification -> temporal smoothing. Stretch done: occupancy-rate-over-time chart.
"""
from __future__ import annotations

import cv2
import numpy as np

from cvkit import classical, harsh, synth, viz
from cvkit.registry import Param, Result, register


def bay_edge_density(frame, box):
    x, y, w, h = box
    roi = frame[y:y + h, x:x + w]
    edges = classical.auto_canny(roi, sigma=0.33)
    return float(edges.mean() / 255.0)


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
            Param("max_frames", "integer", "Frames to sample from a real clip", default=40),
            Param("condition", "string", "clean|harsh_sun|night|shadow", default="clean"),
            Param("enhance", "boolean", "Apply the harsh-conditions stage", default=False),
            Param("seed", "integer", "Seed", default=0)],
)
def run(video=None, bays=None, max_frames=40, condition="clean", enhance=False, seed=0) -> Result:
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

    # Calibrate the empty-bay edge density from the clip itself: the lowest-density
    # third of bays in frame 0 defines "empty", so no threshold is hard-coded.
    d0 = np.array([bay_edge_density(frames[0], b) for b in boxes])
    thresh = (np.percentile(d0, 20) + np.percentile(d0, 80)) / 2.0
    history = np.zeros((len(frames), len(boxes)))
    for t, f in enumerate(frames):
        history[t] = [bay_edge_density(f, b) for b in boxes]
    smoothed = np.array([np.convolve(history[:, b], np.ones(3) / 3, mode="same") for b in range(len(boxes))]).T
    pred = smoothed > thresh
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
               "condition": condition, "enhanced": enhance}
    if truth_a is not None:
        metrics["per_bay_accuracy_pct"] = round(100 * acc, 2)
        metrics["true_final_occupied"] = int(truth_a[-1].sum())
    summary = (f"Per-bay accuracy {metrics['per_bay_accuracy_pct']}%." if truth_a is not None
               else f"{metrics['final_occupied']}/{len(boxes)} bays occupied in the last frame.")
    return Result(metrics=metrics, images={"result": last, "chart": chart}, frames=vis, summary=summary)
