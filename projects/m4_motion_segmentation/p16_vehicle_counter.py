"""Project 16 -- Cairo Junction Vehicle Counter & Classifier (Tier 3).

MOG2 background subtraction + morphology -> tracking -> line-crossing counter ->
frozen-feature classifier on each detection crop -> per-class tallies.

Two trackers
------------
``tracker="centroid"`` is the original course pipeline: a 20-frame MOG2 memory and
nearest-centroid matching. With that memory MOG2 accepts a new colour as background
after about two frames, so a slow vehicle dissolves into scattered pieces and each
piece is counted. ``tracker="kalman"`` keeps MOG2 but gives it a longer
memory, evens out camera exposure, joins pieces stacked along the direction of
travel, predicts each track with a constant-velocity Kalman filter, matches with the
Hungarian algorithm, drops lost tracks, and counts a track only once it has been
seen clearly on both sides of the line. Its settings (``KALMAN_CONFIG``) were chosen
by ``scripts/p16_tracker_select.py`` on synthetic tuning seeds only. It assumes vehicles
longer than wide that travel up or down the frame.

``tracker="auto"`` (default) uses "kalman" for a real clip and "centroid" for the
synthetic junction, whose blocks are wider than long and can drive through each other,
so joining stacked pieces there merges different vehicles.

Stretch done: rough speed from frame-to-frame displacement and a metres-per-pixel
scale derived from the camera calibration.

Where the speed scale comes from
--------------------------------
Pass ``calibration=calibration.npz`` (from ``scripts/calibrate_camera.py``) with
``camera_height_m`` and the scale is computed from the focal length and the
mounting height, and the frames are undistorted first. Without it the scale falls
back to the ``metres_per_pixel`` argument, and ``scale_source`` in the metrics
says "assumed" -- a speed from an assumed scale is a number with no units behind
it, and the metrics should not hide that.
"""
from __future__ import annotations

import pathlib

import cv2
import numpy as np

from cvkit import classical, geometry, harsh, learn, synth, viz
from cvkit.registry import Param, Result, register

CLASSES = ["car", "bus", "truck", "motorcycle"]
# The detector's area threshold and morphology were built on the synthetic junction,
# which is 820 px wide. Wider real frames are scaled down to it (never up), which also
# keeps a 1080p clip from holding gigabytes of frames.
WORK_WIDTH = 820
# Gap in pixels (at the working width) within which MOG2 boxes are merged into one
# vehicle. Chosen by scripts/p16_merge_select.py on synthetic tuning seeds only; the
# choice and every candidate's error are in reports/P16_MERGE_SELECTION.json.
MERGE_GAP_PX = 0
# Settings of the "kalman" path. history, stack_gap and gain come from the committed
# selection in reports/P16_TRACKER_SELECTION.json (a test checks they agree).
KALMAN_CONFIG = {"history": 300, "stack_gap": 0.5, "gain": False}
TRACKERS = ("auto", "kalman", "centroid")


def crossing_direction(prev_y, y, line_y):
    """'down' or 'up' when a centroid crosses the counting line between two frames, else None."""
    if prev_y < line_y <= y:
        return "down"
    if prev_y >= line_y > y:
        return "up"
    return None


def merge_fragments(boxes, gap):
    """Merge (x, y, w, h) boxes that lie within ``gap`` pixels of each other, repeatedly.

    Background subtraction can cut one vehicle into several blobs (windscreen, rear
    window, roof); merging boxes that nearly touch puts them back together.
    """
    boxes = [tuple(int(v) for v in b) for b in boxes]
    if gap <= 0:
        return boxes
    merged = True
    while merged:
        merged = False
        for i in range(len(boxes)):
            for j in range(i + 1, len(boxes)):
                ax, ay, aw, ah = boxes[i]
                bx, by, bw, bh = boxes[j]
                hgap = max(bx - (ax + aw), ax - (bx + bw))
                vgap = max(by - (ay + ah), ay - (by + bh))
                if hgap <= gap and vgap <= gap:
                    x0, y0 = min(ax, bx), min(ay, by)
                    x1, y1 = max(ax + aw, bx + bw), max(ay + ah, by + bh)
                    boxes[i] = (x0, y0, x1 - x0, y1 - y0)
                    del boxes[j]
                    merged = True
                    break
            if merged:
                break
    return boxes


def scale_intrinsics(K, factor):
    """Camera matrix for frames resized by ``factor``: focal lengths and principal
    point scale with the image; the last row stays."""
    K = np.array(K, dtype=np.float64, copy=True)
    K[:2] *= factor
    return K


def source_width(path):
    """Width in pixels of the clip as stored, before any downscale."""
    cap = cv2.VideoCapture(str(path))
    w = cap.get(cv2.CAP_PROP_FRAME_WIDTH)
    cap.release()
    return w


def read_video(path, max_frames=600, stride=1):
    """Read frames from a real clip, scaled down to ``WORK_WIDTH`` if wider. Raises if
    the file cannot be opened or holds no frames, so a bad path can never fall back
    silently to the synthetic junction."""
    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened():
        raise FileNotFoundError(f"cannot open video: {path}")
    fps = cap.get(cv2.CAP_PROP_FPS) or 0.0
    frames, i = [], 0
    while len(frames) < max_frames:
        ok, f = cap.read()
        if not ok:
            break
        if i % stride == 0:
            if f.shape[1] > WORK_WIDTH:
                f = cv2.resize(f, (WORK_WIDTH, round(f.shape[0] * WORK_WIDTH / f.shape[1])),
                               interpolation=cv2.INTER_AREA)
            frames.append(f)
        i += 1
    cap.release()
    if not frames:
        raise ValueError(f"no frames could be read from {path}")
    return frames, fps


def crops_from_folder(root, size=48):
    """Labelled real crops at ``root/<class>/*.jpg`` (class names from CLASSES).
    Returns (crops, labels, sizes) or None when the folder holds fewer than two
    known classes."""
    root = pathlib.Path(root)
    if not root.is_dir():
        raise FileNotFoundError(f"crop folder not found: {root}")
    crops, labels, sizes = [], [], []
    for ci, cname in enumerate(CLASSES):
        for f in sorted(p for p in (root / cname).glob("*") if p.suffix.lower() in (".jpg", ".jpeg", ".png", ".bmp")):
            im = cv2.imread(str(f))
            if im is None or min(im.shape[:2]) < 8:
                continue
            h, w = im.shape[:2]
            crops.append(cv2.resize(im, (size, size)))
            labels.append(ci)
            sizes.append((w, h))
    if len(set(labels)) < 2:
        return None
    return crops, labels, sizes


def train_classifier(seeds=(11, 12, 13, 14), crops_dir=None, detector=None):
    if crops_dir:
        got = crops_from_folder(crops_dir)
        if got is None:
            raise ValueError(f"{crops_dir} needs crops for at least two of {CLASSES}")
        crops, labels, sizes = got
        feats, used = learn.extract_features(crops)
        feats = np.hstack([feats, footprint(sizes)])
        return learn.fit_head(feats, labels, backbone=used), used, f"real crops ({len(crops)} from {crops_dir})"
    # Train on the boxes the detector produces, not the ground-truth boxes. MOG2
    # boxes are shorter than the true ones and split large vehicles, so a head
    # trained on true boxes learned a footprint it is never shown at run time
    # (a detected car has a bus's aspect ratio). Each detection takes the class of
    # the true box it overlaps most; the truth only labels, it never shapes a crop.
    crops, labels, sizes = [], [], []
    for s in seeds:
        frames, truth = synth.traffic_clip(40, seed=s)
        for t, boxes in enumerate((detector or detect)(frames)):
            gt = [b for b in truth["boxes"] if b["frame"] == t]
            f = frames[t]
            for x, y, w, h in boxes:
                if not gt or not (y > 2 and y + h < f.shape[0] - 2):   # same rule as at run time
                    continue
                best = max(gt, key=lambda b: box_iou((x, y, w, h), b["box"]))
                crop = f[y:y + h, x:x + w]
                if box_iou((x, y, w, h), best["box"]) < 0.1 or not crop.size or min(crop.shape[:2]) < 8:
                    continue
                crops.append(cv2.resize(crop, (48, 48)))
                labels.append(CLASSES.index(best["class"]))
                sizes.append((w, h))
    feats, used = learn.extract_features(crops)
    feats = np.hstack([feats, footprint(sizes)])
    return learn.fit_head(feats, labels, backbone=used), used, "synthetic junction detections"


def box_iou(a, b):
    """Intersection over union of two (x, y, w, h) boxes."""
    ax, ay, aw, ah = a
    bx, by, bw, bh = b
    iw = max(0, min(ax + aw, bx + bw) - max(ax, bx))
    ih = max(0, min(ay + ah, by + bh) - max(ay, by))
    inter = iw * ih
    union = aw * ah + bw * bh - inter
    return inter / union if union > 0 else 0.0


def footprint(sizes):
    """Vehicle classes differ mostly in footprint, which resizing every crop to
    48x48 throws away. Feed it back in explicitly, repeated so it is not drowned
    out by the thousands of appearance features."""
    a = np.array([[w, h, w / max(h, 1), w * h / 1000.0] for w, h in sizes], np.float32)
    return np.repeat(a, 25, axis=1)


def detect(frames):
    sub = cv2.createBackgroundSubtractorMOG2(history=20, varThreshold=40, detectShadows=False)
    out = []
    for f in frames:
        m = sub.apply(f)
        m = classical.clean_mask(m, 5, 9)
        cnts, _ = cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        out.append(merge_fragments([cv2.boundingRect(c) for c in cnts if cv2.contourArea(c) > 250],
                                   MERGE_GAP_PX))
    return out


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
    """Vehicle boxes per frame for the "kalman" path."""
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
            "box": box, "hits": 1, "missed": 0, "side": 0, "counted": False, "cls": [], "hist": [c.copy()]}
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
                    t["hist"].append(cs[k].copy())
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


class Tracker:
    def __init__(self, max_dist=60):
        self.tracks, self.next_id, self.max_dist = {}, 0, max_dist

    def update(self, boxes):
        assigned = {}
        for b in boxes:
            c = np.array([b[0] + b[2] / 2, b[1] + b[3] / 2])
            best, bd = None, self.max_dist
            for tid, t in self.tracks.items():
                if tid in assigned.values():
                    continue
                d = np.linalg.norm(c - t["c"])
                if d < bd:
                    best, bd = tid, d
            if best is None:
                best = self.next_id
                self.next_id += 1
                self.tracks[best] = {"c": c, "prev": c, "counted": False, "cls": [], "hist": []}
            t = self.tracks[best]
            t["prev"], t["c"] = t["c"], c
            t["hist"].append(c.copy())
            assigned[tuple(b)] = best
        return assigned


@register(
    id=16, slug="vehicle_counter", title="Cairo Junction Vehicle Counter & Classifier", tier=3,
    milestone="m4_motion_segmentation",
    problem="Count and classify vehicles crossing a line from one fixed camera.",
    pipeline="MOG2 + morphology -> tracking -> line-crossing -> CNN-feature classifier -> tallies",
    stretch="Speed from displacement and scale",
    needs_dataset="optional traffic clip; synthetic junction used otherwise",
    harsh_aware=True,
    params=[Param("video", "string", "Fixed-camera traffic clip (omit for synthetic)"),
            Param("line_y_frac", "number", "Counting line height as a fraction of frame height (real video only)", default=0.62),
            Param("crops_dir", "string", "Folder of labelled vehicle crops, <class>/*.jpg, to train the classifier on"),
            Param("max_frames", "integer", "Most frames to read from a real video", default=600),
            Param("calibration", "string", "Path to calibration.npz; the speed scale is derived from it instead of assumed"),
            Param("camera_height_m", "number", "Camera height above the road, used with calibration", default=6.0),
            Param("camera_pitch_deg", "number", "Camera tilt from horizontal (90 = straight down)", default=35.0),
            Param("metres_per_pixel", "number", "Fallback ground scale when there is no calibration", default=0.06),
            Param("fps", "number", "Frame rate for speed", default=10.0),
            Param("tracker", "string", "kalman: long-memory MOG2 + Kalman/Hungarian tracks; centroid: the original pipeline; "
                  "auto: kalman for a real clip, centroid for the synthetic junction", default="auto"),
            Param("condition", "string", "clean|harsh_sun|night|shadow", default="clean"),
            Param("enhance", "boolean", "Apply the harsh-conditions stage", default=False),
            Param("seed", "integer", "Seed", default=0)],
)
def run(video=None, line_y_frac=0.62, crops_dir=None, max_frames=600, calibration=None,
        camera_height_m=6.0, camera_pitch_deg=35.0, metres_per_pixel=0.06, fps=10.0,
        tracker="auto", condition="clean", enhance=False, seed=0) -> Result:
    if tracker not in TRACKERS:
        raise ValueError(f"tracker must be one of {TRACKERS}, not {tracker!r}")
    tracker_name = tracker if tracker != "auto" else ("kalman" if video else "centroid")
    if video:
        frames, video_fps = read_video(video, max_frames=int(max_frames))
        if video_fps and video_fps > 0:
            fps = video_fps
        truth = None
        line_y = int(frames[0].shape[0] * float(line_y_frac))
    else:
        frames, truth = synth.traffic_clip(60, seed=seed)
        line_y = truth["line_y"]
    frames = [harsh.degrade(f, condition, seed + i) for i, f in enumerate(frames)]
    if enhance:
        frames = harsh.enhance_clip(frames, "light")

    scale_source, cal_rms = "assumed (no calibration supplied)", None
    if calibration:
        K, dist, cal_rms = geometry.load_calibration(calibration)
        if video:   # K was calibrated on the clip's own size; follow read_video's downscale
            src_w = source_width(video)
            if src_w and src_w != frames[0].shape[1]:
                K = scale_intrinsics(K, frames[0].shape[1] / src_w)
        frames = [geometry.undistort(f, K, dist) for f in frames]
        metres_per_pixel = geometry.ground_scale_from_calibration(
            K, camera_height_m * 1000.0, camera_pitch_deg)
        scale_source = (f"calibration.npz (f={float((K[0, 0] + K[1, 1]) / 2):.0f} px, "
                        f"h={camera_height_m} m, pitch={camera_pitch_deg} deg, "
                        "image-centre scale)")
    detector = detect if tracker_name == "centroid" else (lambda fs: detect_whole(fs, **KALMAN_CONFIG))
    head, used, train_source = train_classifier(crops_dir=crops_dir, detector=detector)
    dets = detector(frames)
    pairs = []   # (predicted, true) class per counted vehicle, synthetic only
    tracker = Tracker() if tracker_name == "centroid" else KalmanTracker(line_y)
    counts, speeds, vis_frames = {c: 0 for c in CLASSES}, [], []
    directions = {"down": 0, "up": 0}
    for t, (f, boxes) in enumerate(zip(frames, dets)):
        assigned = tracker.update(boxes)
        vis = f.copy()
        cv2.line(vis, (0, line_y), (f.shape[1], line_y), viz.YELLOW, 2)
        for b, tid in assigned.items():
            x, y, w, h = b
            tr = tracker.tracks[tid]
            crop = f[y:y + h, x:x + w]
            fully_visible = y > 2 and y + h < f.shape[0] - 2     # skip half-entered vehicles
            if crop.size and min(crop.shape[:2]) >= 8 and fully_visible:
                fe, _ = learn.extract_features([cv2.resize(crop, (48, 48))], "torch" if "mobilenet" in used else "classical")
                fe = np.hstack([fe, footprint([(w, h)])])
                tr["cls"].append(int(head.predict(fe)[0]))
            direction = (crossing_direction(tr["prev"][1], tr["c"][1], line_y) if tracker_name == "centroid"
                         else tracker.crossing(tid))
            if not tr["counted"] and direction and tr["cls"]:
                cls = CLASSES[int(np.bincount(tr["cls"]).argmax())]
                counts[cls] += 1
                directions[direction] += 1
                tr["counted"] = True
                if truth is not None:
                    gt = [b for b in truth["boxes"] if b["frame"] == t]
                    if gt:
                        cx, cy = tr["c"]
                        near = min(gt, key=lambda b: (b["box"][0] + b["box"][2] / 2 - cx) ** 2
                                   + (b["box"][1] + b["box"][3] / 2 - cy) ** 2)
                        pairs.append((cls, near["class"]))
                if len(tr["hist"]) > 2:
                    d = np.linalg.norm(tr["hist"][-1] - tr["hist"][0]) / (len(tr["hist"]) - 1)
                    speeds.append(d * metres_per_pixel * fps * 3.6)
            cv2.rectangle(vis, (x, y), (x + w, y + h), viz.GREEN, 2)
            if tr["cls"]:
                cv2.putText(vis, CLASSES[tr["cls"][-1]], (x, y - 4), cv2.FONT_HERSHEY_SIMPLEX, 0.5, viz.WHITE, 1, cv2.LINE_AA)
        vis_frames.append(viz.label(vis, f"count {sum(counts.values())}", (10, 24), viz.YELLOW))
    total = sum(counts.values())
    if truth is None:
        h, w = frames[0].shape[:2]
        metrics = {"data_source": f"video {pathlib.Path(str(video)).name}", "is_real_data": True,
                   "frames_read": len(frames), "frame_size": [int(w), int(h)], "fps_used": round(float(fps), 2),
                   "line_y": line_y, "counted_total": total, "counted_by_class": counts,
                   "counted_down": directions["down"], "counted_up": directions["up"],
                   "merge_gap_px": MERGE_GAP_PX, "tracker": tracker_name, "work_width_px": WORK_WIDTH,
                   "ground_truth": "none supplied; counts are unverified",
                   "classifier_trained_on": train_source,
                   "mean_speed_kmh": round(float(np.mean(speeds)), 1) if speeds else None,
                   "metres_per_pixel": round(float(metres_per_pixel), 5),
                   "scale_source": scale_source, "calibration_rms_px": cal_rms,
                   "classifier_backbone": used, "condition": condition, "enhanced": enhance}
        return Result(metrics=metrics, images={"result": vis_frames[len(vis_frames) // 2]}, frames=vis_frames[::2],
                      summary=f"[{metrics['data_source']}, {len(frames)} frames] counted {total}; by class {counts}. "
                              "No ground truth supplied, so this is a count, not an accuracy.")
    tc = truth["counts"]
    per_class_err = {c: abs(counts[c] - tc.get(c, 0)) for c in CLASSES}
    metrics = {"data_source": "synthetic junction", "is_real_data": False,
               "counted_total": total, "true_total": truth["total"],
               "count_error": abs(total - truth["total"]),
               "counted_down": directions["down"], "counted_up": directions["up"],
               "merge_gap_px": MERGE_GAP_PX, "tracker": tracker_name,
               "counted_by_class": counts, "true_by_class": {c: tc.get(c, 0) for c in CLASSES},
               "class_correct_pct": round(100 * (1 - sum(per_class_err.values()) / max(2 * truth["total"], 1)), 1),
               "class_correct_pct_definition": "agreement of per-class tallies with the true tallies, not per-vehicle accuracy",
               "per_vehicle_class_accuracy_pct": (round(100 * sum(p == g for p, g in pairs) / len(pairs), 1)
                                                  if pairs else None),
               "per_vehicle_pairs": len(pairs),
               "classifier_trained_on": train_source,
               "mean_speed_kmh": round(float(np.mean(speeds)), 1) if speeds else None,
               "metres_per_pixel": round(float(metres_per_pixel), 5),
               "scale_source": scale_source, "calibration_rms_px": cal_rms,
               "classifier_backbone": used, "condition": condition, "enhanced": enhance}
    return Result(metrics=metrics, images={"result": vis_frames[len(vis_frames) // 2]}, frames=vis_frames[::2],
                  summary=f"[synthetic junction] counted {total} of {truth['total']}; by class {counts}.")
