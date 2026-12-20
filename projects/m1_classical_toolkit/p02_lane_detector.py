"""Project 2 -- Ring-Road Lane & Vehicle-Edge Detector (Tier 1).

Classical and auditable: grayscale+blur -> Canny -> trapezoid ROI -> HoughLinesP
-> slope-based left/right split -> temporal smoothing. Stretch: lane-departure
warning from the offset between the lane centre and the image centre.
"""
from __future__ import annotations

import cv2
import numpy as np

from cvkit import classical, harsh, synth, viz
from cvkit.registry import Param, Result, register


def roi_mask(shape, top_frac: float = 0.45):
    h, w = shape[:2]
    poly = np.array([[(0, h), (int(w * 0.42), int(h * top_frac)),
                      (int(w * 0.58), int(h * top_frac)), (w, h)]], np.int32)
    mask = np.zeros((h, w), np.uint8)
    cv2.fillPoly(mask, poly, 255)
    return mask, poly


def fit_lane(segments, h: int, top_y: int):
    """Slope-split segments, average each side as a line x = m*y + b."""
    left, right = [], []
    for x1, y1, x2, y2 in segments:
        if y1 == y2:
            continue
        m = (x2 - x1) / (y2 - y1)          # dx/dy, stable for near-vertical lines
        b = x1 - m * y1
        length = np.hypot(x2 - x1, y2 - y1)
        if -2.2 < m < -0.25:
            left.append((m, b, length))
        elif 0.25 < m < 2.2:
            right.append((m, b, length))

    def avg(side):
        if not side:
            return None
        a = np.array(side)
        w = a[:, 2] / a[:, 2].sum()
        return float((a[:, 0] * w).sum()), float((a[:, 1] * w).sum())

    return avg(left), avg(right)


class LaneTracker:
    """Exponential smoothing over frames -- the 'temporal smoothing' step."""

    def __init__(self, alpha: float = 0.25):
        self.alpha, self.left, self.right = alpha, None, None

    def update(self, left, right):
        def blend(old, new):
            if new is None:
                return old
            if old is None:
                return new
            return tuple(self.alpha * n + (1 - self.alpha) * o for o, n in zip(old, new))
        self.left, self.right = blend(self.left, left), blend(self.right, right)
        return self.left, self.right


def raw_lanes(frame, top_frac: float = 0.45):
    """This frame's own left/right lines, before any smoothing (None where not found)."""
    h = frame.shape[0]
    edges = classical.auto_canny(frame, sigma=0.4)
    mask, poly = roi_mask(frame.shape, top_frac)
    segs = classical.hough_segments(cv2.bitwise_and(edges, mask),
                                    min_len=int(h * 0.06), max_gap=int(h * 0.04),
                                    threshold=int(h * 0.05))
    left, right = fit_lane(segs, h, int(h * top_frac))
    return left, right, edges, segs, poly


def detect_frame(frame, tracker: LaneTracker, top_frac: float = 0.45):
    h, w = frame.shape[:2]
    left, right, edges, segs, poly = raw_lanes(frame, top_frac)
    left, right = tracker.update(left, right)
    centre = None
    if left and right:
        y = h - 1
        centre = (left[0] * y + left[1] + right[0] * y + right[1]) / 2.0
    return left, right, centre, edges, segs, poly


def draw(frame, left, right, centre, poly, top_frac, warn_px):
    h, w = frame.shape[:2]
    out = frame.copy()
    ytop = int(h * top_frac)
    if left and right:
        pts = np.array([[left[0] * h + left[1], h], [left[0] * ytop + left[1], ytop],
                        [right[0] * ytop + right[1], ytop], [right[0] * h + right[1], h]], np.int32)
        ov = out.copy()
        cv2.fillPoly(ov, [pts], viz.GREEN)
        out = cv2.addWeighted(ov, 0.28, out, 0.72, 0)
        cv2.line(out, tuple(pts[0]), tuple(pts[1]), viz.GREEN, 5, cv2.LINE_AA)
        cv2.line(out, tuple(pts[3]), tuple(pts[2]), viz.GREEN, 5, cv2.LINE_AA)
    if centre is not None:
        off = centre - w / 2.0
        cv2.line(out, (int(w / 2), h - 40), (int(w / 2), h - 8), viz.YELLOW, 3)
        cv2.line(out, (int(centre), h - 40), (int(centre), h - 8), viz.BLUE, 3)
        if abs(off) > warn_px:
            out = viz.label(out, "LANE DEPARTURE", (w // 2 - 120, 40), viz.RED, 0.9, 3)
    return out


def measure_video(path, max_frames=None, top_frac: float = 0.45):
    """Run the detector over a whole clip, one frame at a time, and say how it behaved.

    Real dashcam footage has no lane ground truth, so nothing here is an accuracy:

    * ``lane_found_pct``: frames where *that frame* found both lines (before smoothing).
    * ``lane_shown_pct``: frames where the smoothed tracker draws a lane; it holds the
      last lane through misses, so it is never lower than the found rate.
    * ``centre_jitter_px_median`` / ``_p95``: frame-to-frame change of the smoothed lane
      centre at the bottom of the image, over consecutive frames that both have one.
    * ``centre_offset_px_std``: spread of the centre's offset from the image centre.

    Frames are streamed, not held, so a 1280x720 clip of any length fits in memory.
    """
    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened():
        cap.release()
        raise FileNotFoundError(f"cannot open video: {path}")
    fps = cap.get(cv2.CAP_PROP_FPS) or 0.0
    tracker = LaneTracker()
    n = found = shown = 0
    centres, w = [], None
    while max_frames is None or n < max_frames:
        ok, frame = cap.read()
        if not ok:
            break
        h, w = frame.shape[:2]
        left, right, *_ = raw_lanes(frame, top_frac)
        found += int(left is not None and right is not None)
        sl, sr = tracker.update(left, right)
        centre = None
        if sl and sr:
            shown += 1
            centre = (sl[0] * (h - 1) + sl[1] + sr[0] * (h - 1) + sr[1]) / 2.0
        centres.append(centre)
        n += 1
    cap.release()
    if n == 0:
        raise ValueError(f"no frames could be read from {path}")
    steps = [abs(b - a) for a, b in zip(centres, centres[1:]) if a is not None and b is not None]
    offsets = [c - w / 2.0 for c in centres if c is not None]
    return {"frames": n, "fps": round(float(fps), 3), "frame_width": int(w),
            "lane_found_pct": round(100 * found / n, 1), "lane_shown_pct": round(100 * shown / n, 1),
            "centre_jitter_px_median": round(float(np.median(steps)), 2) if steps else 0.0,
            "centre_jitter_px_p95": round(float(np.percentile(steps, 95)), 2) if steps else 0.0,
            "centre_offset_px_std": round(float(np.std(offsets)), 2) if offsets else 0.0,
            "ground_truth": "none: lane-found rate and centre stability only, not accuracy"}


@register(
    id=2, slug="lane_detector", title="Ring-Road Lane & Vehicle-Edge Detector", tier=1,
    milestone="m1_classical_toolkit",
    problem="Explainable lane-marking detection for dashcam footage.",
    pipeline="gray+blur -> Canny -> trapezoid ROI -> HoughLinesP -> slope split -> temporal smoothing",
    stretch="Lane-departure warning; day/night robustness",
    harsh_aware=True,
    params=[Param("video", "string", "Path to a dashcam clip (omit for the synthetic road)"),
            Param("condition", "string", "clean|harsh_sun|night|shadow", default="clean"),
            Param("enhance", "boolean", "Apply the harsh-conditions stage", default=False),
            Param("frames", "integer", "Frames to process", default=24),
            Param("seed", "integer", "Seed", default=0)],
)
def run(video: str | None = None, condition: str = "clean", enhance: bool = False,
        frames: int = 24, seed: int = 0) -> Result:
    truth = None
    if video:
        cap, clip = cv2.VideoCapture(video), []
        while len(clip) < frames:
            ok, f = cap.read()
            if not ok:
                break
            clip.append(f)
        cap.release()
        if not clip:
            raise FileNotFoundError(video)
    else:
        clip, truth = synth.road_frames(frames, seed=seed, night=(condition == "night"))
        if condition == "night":
            condition_apply = "clean"   # synth already renders night
        else:
            condition_apply = condition
    tracker, out_frames, errs, detected, warned = LaneTracker(), [], [], 0, 0
    srcs = [f if not video and condition == "night" else harsh.degrade(f, condition, seed + i)
            for i, f in enumerate(clip)]
    if enhance:
        srcs = harsh.enhance_clip(srcs)   # one decision per clip, so frames do not flicker
    for i, src in enumerate(srcs):
        left, right, centre, edges, segs, poly = detect_frame(src, tracker)
        h, w = src.shape[:2]
        if left and right:
            detected += 1
        if centre is not None and truth is not None:
            errs.append(abs(centre - truth[i]))
        warned += int(centre is not None and abs(centre - w / 2) > 0.06 * w)
        out_frames.append(draw(src, left, right, centre, poly, 0.45, 0.06 * w))

    metrics = {"frames": len(clip), "lane_detected_pct": round(100 * detected / len(clip), 1),
               "departure_warning_frames": warned, "condition": condition, "enhanced": enhance}
    if errs:
        metrics["centre_error_px_mean"] = round(float(np.mean(errs)), 2)
    mid = out_frames[len(out_frames) // 2]
    return Result(metrics=metrics, images={"result": mid, "edges": edges},
                  frames=out_frames,
                  summary=f"Lane found in {metrics['lane_detected_pct']}% of frames"
                          + (f", mean centre error {metrics['centre_error_px_mean']} px." if errs else "."))
