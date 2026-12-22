"""A second vehicle tracker for overhead traffic clips: project 16's comparison arm.

Project 16's own pipeline uses a 20-frame MOG2 memory and nearest-centroid matching.
With that memory MOG2 accepts a new colour as background after about two frames, so a
slow vehicle dissolves into scattered pieces and each piece is counted. This arm keeps
MOG2 but gives it a longer memory, joins pieces stacked along the direction of travel,
predicts each track with a constant-velocity Kalman filter, matches with the Hungarian
algorithm, drops lost tracks, and counts a track only once it has been seen clearly on
both sides of the line.

It assumes vehicles longer than wide that travel up or down the frame. On scenes that
break this (``synth.traffic_clip``, whose blocks are wider than long and can overlap) it
does worse than the original. ``KALMAN_CONFIG`` was chosen by
``scripts/p16_tracker_select.py`` on synthetic tuning seeds only.

    from cvkit import tracking
    tracking.count_video("clip.mp4")
"""
from __future__ import annotations

import cv2
import numpy as np

from . import classical

# From reports/P16_TRACKER_SELECTION.json (a test checks they agree).
KALMAN_CONFIG = {"history": 300, "stack_gap": 0.5, "gain": False}
# From reports/P16_SCENE_SELECTION.json (a test checks they agree).
ELONGATION_THRESHOLD = 1.0


def even_exposure(frames):
    """Scale each frame so its median brightness matches the clip's typical frame.

    A camera on auto-exposure darkens the whole road when a white car fills the view,
    which background subtraction would read as movement everywhere.
    """
    med = np.array([max(float(np.median(f[::4, ::4])), 1.0) for f in frames])
    target = float(np.median(med))
    return [f if abs(m - target) < 1 else cv2.convertScaleAbs(f, alpha=target / m) for f, m in zip(frames, med)]


def stack_fragments(boxes, gap_frac, min_overlap=0.5):
    """Join boxes that sit in one column and nearly touch along the direction of travel.

    Two boxes join when they share at least ``min_overlap`` of the narrower one's
    width and the vertical gap is at most ``gap_frac`` of the wider one's width.
    Vehicles side by side share no width, so they are never joined.
    """
    boxes = [tuple(int(v) for v in b) for b in boxes]
    if gap_frac <= 0:
        return boxes
    i = 0
    while i < len(boxes):
        ax, ay, aw, ah = boxes[i]
        for j in range(len(boxes)):
            if j == i:
                continue
            bx, by, bw, bh = boxes[j]
            share = min(ax + aw, bx + bw) - max(ax, bx)
            vgap = max(by - (ay + ah), ay - (by + bh))
            if share >= min_overlap * min(aw, bw) and vgap <= gap_frac * max(aw, bw):
                x0, y0 = min(ax, bx), min(ay, by)
                boxes[i] = (x0, y0, max(ax + aw, bx + bw) - x0, max(ay + ah, by + bh) - y0)
                del boxes[j]
                i = -1          # the grown box may now reach others: start again
                break
        i += 1
    return boxes


def detect_whole(frames, history, stack_gap, gain, max_frame_share=0.6):
    """Vehicle boxes per frame."""
    if gain:
        frames = even_exposure(frames)
    sub = cv2.createBackgroundSubtractorMOG2(history=int(history), varThreshold=40, detectShadows=False)
    out = []
    for f in frames:
        m = classical.clean_mask(sub.apply(f), 5, 9)
        cnts, _ = cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        boxes = [cv2.boundingRect(c) for c in cnts if cv2.contourArea(c) > 250]
        # MOG2 calls the whole first frame foreground; no vehicle covers most of the view.
        boxes = [b for b in boxes if b[2] * b[3] < max_frame_share * f.shape[0] * f.shape[1]]
        out.append(stack_fragments(boxes, stack_gap))
    return out


class KalmanTracker:
    """Constant-velocity tracks matched to boxes with the Hungarian algorithm."""

    F = np.array([[1, 0, 1, 0], [0, 1, 0, 1], [0, 0, 1, 0], [0, 0, 0, 1]], float)
    H = np.array([[1, 0, 0, 0], [0, 1, 0, 0]], float)

    def __init__(self, line_y, max_dist=60, max_missed=5, min_hits=3, margin=6):
        self.line_y, self.max_dist, self.max_missed = line_y, max_dist, max_missed
        self.min_hits, self.margin = min_hits, margin
        self.tracks, self.next_id = {}, 0

    def _start(self, c, box):
        self.tracks[self.next_id] = {
            "x": np.array([c[0], c[1], 0.0, 0.0]), "P": np.diag([50.0, 50.0, 200.0, 200.0]), "c": c, "prev": c,
            "box": box, "hits": 1, "missed": 0, "side": 0, "counted": False, "in_view": False}
        self.next_id += 1
        return self.next_id - 1

    def update(self, boxes):
        """Match this frame's boxes; returns ``{box: track id}``."""
        from scipy.optimize import linear_sum_assignment
        for t in self.tracks.values():
            t["x"] = self.F @ t["x"]
            t["P"] = self.F @ t["P"] @ self.F.T + np.diag([4.0, 4.0, 2.0, 2.0])
        ids = list(self.tracks)
        cs = [np.array([b[0] + b[2] / 2, b[1] + b[3] / 2]) for b in boxes]
        assigned = {}
        if ids and boxes:
            cost = np.array([[np.linalg.norm(self.tracks[i]["x"][:2] - c) for c in cs] for i in ids])
            # a box grows as its vehicle enters, moving its centre: allow for the box size
            gate = np.array([[max(self.max_dist, 0.5 * max(b[2:])) for b in boxes] for _ in ids])
            cost = np.where(cost <= gate, cost, 1e6)
            for r, k in zip(*linear_sum_assignment(cost)):
                if cost[r, k] < 1e6:
                    t = self.tracks[ids[r]]
                    S = self.H @ t["P"] @ self.H.T + np.eye(2) * 25.0
                    K = t["P"] @ self.H.T @ np.linalg.inv(S)
                    t["x"] = t["x"] + K @ (cs[k] - t["x"][:2])
                    t["P"] = (np.eye(4) - K @ self.H) @ t["P"]
                    t["prev"], t["c"], t["box"] = t["c"], cs[k], boxes[k]
                    t["hits"] += 1
                    t["missed"] = 0
                    assigned[tuple(boxes[k])] = ids[r]
        matched = set(assigned.values())
        for i in ids:
            if i not in matched:
                self.tracks[i]["missed"] += 1
                if self.tracks[i]["missed"] > self.max_missed:
                    del self.tracks[i]
        for b, c in zip(boxes, cs):
            if tuple(b) not in assigned:
                assigned[tuple(b)] = self._start(c, b)
        return assigned

    def crossing(self, tid):
        """'down'/'up' the first time a confirmed track is clearly on the other side of the line."""
        t = self.tracks[tid]
        off = t["c"][1] - self.line_y
        side = 0 if abs(off) < self.margin else (1 if off > 0 else -1)
        if side == 0:
            return None
        if t["side"] == 0:
            t["side"] = side
        if side != t["side"] and t["hits"] >= self.min_hits:
            t["side"] = side
            return "down" if side > 0 else "up"
        return None


def count_crossings(boxes_per_frame, frame_height, line_y):
    """``{"down": n, "up": n}`` for per-frame boxes. As in project 16, a vehicle must have
    been fully in view at least once before it is counted, and counts once."""
    tracker, seen = KalmanTracker(line_y), {"down": 0, "up": 0}
    for boxes in boxes_per_frame:
        for (x, y, w, h), tid in tracker.update(boxes).items():
            t = tracker.tracks[tid]
            if y > 2 and y + h < frame_height - 2 and min(w, h) >= 8:
                t["in_view"] = True
            direction = tracker.crossing(tid)
            if direction and not t["counted"] and t["in_view"]:
                t["counted"] = True
                seen[direction] += 1
    return seen


def original_crossings(boxes_per_frame, frame_height, line_y):
    """``{"down": n, "up": n}`` from per-frame boxes with project 16's own centroid tracker."""
    from projects.m4_motion_segmentation import p16_vehicle_counter as p16
    tracker, seen = p16.Tracker(), {"down": 0, "up": 0}
    for boxes in boxes_per_frame:
        for (x, y, w, h), tid in tracker.update(boxes).items():
            t = tracker.tracks[tid]
            if y > 2 and y + h < frame_height - 2 and min(w, h) >= 8:
                t["cls"].append(0)
            direction = p16.crossing_direction(t["prev"][1], t["c"][1], line_y)
            if direction and not t["counted"] and t["cls"]:
                t["counted"] = True
                seen[direction] += 1
    return seen


def elongation(boxes_per_frame, frame_height):
    """Median height/width of the boxes fully in view, before any joining; None without boxes.

    It measures the comparison tracker's own assumption: vehicles longer than wide that
    travel up or down the frame."""
    r = [h / w for boxes in boxes_per_frame for x, y, w, h in boxes if y > 2 and y + h < frame_height - 2]
    return float(np.median(r)) if r else None


def choose_tracker(value):
    """"kalman" when the clip fits the comparison tracker's assumption, else "centroid"."""
    return "kalman" if value is not None and value >= ELONGATION_THRESHOLD else "centroid"


def count_frames(frames, line_y, tracker="auto"):
    """Count crossings with "kalman", "centroid", or "auto" (chosen from the shape of the
    moving regions, never from a count)."""
    from projects.m4_motion_segmentation import p16_vehicle_counter as p16
    if tracker not in ("auto", "kalman", "centroid"):
        raise ValueError(f"tracker must be auto, kalman or centroid, not {tracker!r}")
    height, value, raw = frames[0].shape[0], None, None
    if tracker != "centroid":
        raw = detect_whole(frames, KALMAN_CONFIG["history"], 0.0, KALMAN_CONFIG["gain"])
        value = elongation(raw, height)
    used = choose_tracker(value) if tracker == "auto" else tracker
    if used == "kalman":
        seen = count_crossings([stack_fragments(b, KALMAN_CONFIG["stack_gap"]) for b in raw], height, line_y)
    else:
        seen = original_crossings(p16.detect(frames), height, line_y)
    return {"tracker": used, "elongation": None if value is None else round(value, 3),
            "counted_total": sum(seen.values()), "counted_down": seen["down"], "counted_up": seen["up"]}


def count_video(path, line_y_frac=0.62, max_frames=100000, tracker="auto"):
    """Count the vehicles crossing one horizontal line in a fixed-camera clip."""
    from projects.m4_motion_segmentation.p16_vehicle_counter import read_video
    frames, fps = read_video(path, max_frames=max_frames)
    out = count_frames(frames, int(frames[0].shape[0] * line_y_frac), tracker)
    return {**out, "frames_read": len(frames), "fps": fps}
