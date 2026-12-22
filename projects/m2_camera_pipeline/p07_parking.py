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

import json
from pathlib import Path

from cvkit import classical, geometry, harsh, metrics as M, synth, viz
from cvkit.registry import Param, Result, register

DATASET_JSON = Path(__file__).resolve().parents[2] / "data" / "parking" / "annotations.json"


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


def evaluate_still_dataset(annotations_path, condition="clean", enhance=False, limit=None):
    """Score the bay cue on the annotated aerial stills.

    This dataset is 30 *independent* car parks at 30 different resolutions, not a
    clip from one fixed camera, so neither MOG2 nor temporal smoothing has
    anything to work with: both need a scene that persists across frames. Only
    the static edge cue is scored here, and the metrics say so rather than
    quoting a fused number that no background model contributed to. The clip
    path above is where MOG2 and smoothing are exercised.

    The ground truth is the annotator's rectangle colour, read once by
    ``scripts/import_parking.py``. The drawn overlay is never opened here.
    """
    doc = json.loads(Path(annotations_path).read_text(encoding="utf-8"))
    root = Path(annotations_path).parent
    y_true, y_pred, per_frame, frame_density = [], [], [], []
    for fr in doc["frames"][:limit]:
        img = cv2.imread(str(root / fr["image"]))
        if img is None:
            continue
        img = harsh.degrade(img, condition, 0)
        if enhance:
            img = harsh.enhance(img)
        boxes = [tuple(b["bbox"]) for b in fr["bays"]]
        truth = [bool(b["occupied"]) for b in fr["bays"]]
        if len(boxes) < 3:
            continue                      # a threshold off one or two bays is noise
        dens = np.array([bay_edge_density(img, b) for b in boxes])
        # Threshold from this frame's own bays: resolution, altitude and light
        # differ per scene, so one global cut point would be meaningless.
        pred = dens > _auto_threshold(dens)
        y_true += truth
        y_pred += [bool(v) for v in pred]
        frame_density.append({"density": dens, "truth": np.array(truth)})
        per_frame.append({
            "image": fr["image"], "bays": len(boxes),
            "true_occupied": int(sum(truth)), "pred_occupied": int(pred.sum()),
            "accuracy": round(float((pred == np.array(truth)).mean()), 4),
        })
    rep = M.binary_report(y_true, y_pred, positive=True)
    count_err = [abs(f["pred_occupied"] - f["true_occupied"]) for f in per_frame]

    # Why the per-frame threshold fails, and whether a fixed one does better.
    # The adaptive cut point assumes each car park contains both full and empty
    # bays; in a nearly full park the 20th percentile is itself an occupied bay,
    # so the cut lands inside the occupied cluster and splits it at random. The
    # worst frames are exactly the fullest ones, which is that prediction.
    # The alternative is one density threshold for every scene, fitted on half
    # the frames and scored on the other half -- held out, so the comparison is
    # honest rather than a threshold tuned on its own answer.
    cal = [f for i, f in enumerate(frame_density) if i % 2 == 0]
    ev = [f for i, f in enumerate(frame_density) if i % 2 == 1]
    global_cmp = None
    if cal and ev:
        cal_d = np.concatenate([f["density"] for f in cal])
        cal_y = np.concatenate([f["truth"] for f in cal])
        cuts = np.linspace(cal_d.min(), cal_d.max(), 200)
        best = max(cuts, key=lambda c: M.binary_report(
            cal_y.tolist(), (cal_d > c).tolist(), positive=True)["balanced_accuracy"])
        ev_d = np.concatenate([f["density"] for f in ev])
        ev_y = np.concatenate([f["truth"] for f in ev])
        held = M.binary_report(ev_y.tolist(), (ev_d > best).tolist(), scores=ev_d.tolist(),
                               positive=True)
        adaptive_ev = M.binary_report(
            ev_y.tolist(),
            np.concatenate([f["density"] > _auto_threshold(f["density"]) for f in ev]).tolist(),
            positive=True)
        global_cmp = {
            "method": "one edge-density threshold for every scene",
            "fitted_on": f"{len(cal)} frames (even index)",
            "scored_on": f"{len(ev)} held-out frames (odd index)",
            "threshold": round(float(best), 5),
            "held_out": held,
            "per_frame_adaptive_on_same_frames": adaptive_ev,
        }
        # State which won on each measure rather than asserting one, because on
        # this data they disagree: 76% of all bays are occupied, so a cut that
        # leans towards "occupied" wins on plain accuracy while losing on
        # balanced accuracy. Quoting only the first would be picking the metric
        # that flatters the conclusion.
        d_acc = held["accuracy"] - adaptive_ev["accuracy"]
        d_bal = held["balanced_accuracy"] - adaptive_ev["balanced_accuracy"]
        global_cmp["accuracy_delta_global_minus_adaptive"] = round(d_acc, 4)
        global_cmp["balanced_accuracy_delta_global_minus_adaptive"] = round(d_bal, 4)
        global_cmp["reading"] = (
            f"a single fixed threshold is {'better' if d_acc > 0 else 'worse'} on plain accuracy "
            f"({d_acc:+.3f}) and {'better' if d_bal > 0 else 'worse'} on balanced accuracy "
            f"({d_bal:+.3f}). The cue separates the classes well either way "
            f"(held-out ROC-AUC {held.get('roc_auc')}); what limits this project is where the "
            "cut point is put, not the feature.")

    occupancy_rates = [f["true_occupied"] / f["bays"] for f in per_frame if f["bays"]]
    return {
        "mode": "annotated stills",
        "source": doc.get("dataset"), "frames_scored": len(per_frame),
        "bays_scored": len(y_true),
        "cue": "edge density (static)",
        "temporal_cues_applicable": False,
        "temporal_cues_note": ("MOG2 and temporal smoothing need one persistent scene; these "
                               "frames are 30 unrelated car parks, so neither is scored here"),
        "per_bay": rep,
        "occupancy_count_mae": round(float(np.mean(count_err)), 3) if count_err else None,
        "occupancy_count_rmse": round(float(np.sqrt(np.mean(np.square(count_err)))), 3)
                                if count_err else None,
        "mean_true_occupancy_rate": round(float(np.mean(occupancy_rates)), 3)
                                    if occupancy_rates else None,
        "global_threshold_comparison": global_cmp,
        "worst_frames": sorted(per_frame, key=lambda f: f["accuracy"])[:5],
        "per_frame": per_frame,
    }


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


def sample_clip(video, max_frames):
    """Evenly spaced frames. The clip is read twice so that only the sampled frames are held:
    a five-minute 1080p clip decoded whole would need tens of gigabytes."""
    cap, n = cv2.VideoCapture(video), 0
    while cap.grab():
        n += 1
    cap.release()
    if not n:
        raise FileNotFoundError(video)
    step, frames, cap = max(n // max_frames, 1), [], cv2.VideoCapture(video)
    for i in range(n):
        if len(frames) == max_frames or not cap.grab():
            break
        if i % step == 0:
            ok, frame = cap.retrieve()
            if not ok:
                raise ValueError(f"frame {i} of {video} could not be decoded")
            frames.append(frame)
    cap.release()
    return frames


@register(
    id=7, slug="parking_occupancy", title="Smart Parking Occupancy Counter", tier=2,
    milestone="m2_camera_pipeline",
    problem="Report which marked bays are occupied from one fixed camera.",
    pipeline="bay ROIs -> edge density (+MOG2) per bay -> classify -> temporal smoothing",
    stretch="Occupancy-rate chart over the clip",
    harsh_aware=True,
    needs_dataset=("Annotated aerial car park (data/parking/annotations.json, written by "
                   "scripts/import_parking.py). Without it the clip arm still runs on a "
                   "synthetic scene."),
    params=[Param("video", "string", "Fixed-camera clip (omit for synthetic)"),
            Param("stills", "string", "annotations.json from scripts/import_parking.py; scored "
                                      "separately from the clip because it has no time axis"),
            Param("bays", "string", "Bay boxes as 'x,y,w,h;x,y,w,h;...' in pixels (required with a real clip)"),
            Param("calibration", "string", "Path to calibration.npz from scripts/calibrate_camera.py; undistorts every frame before the bay ROIs are read"),
            Param("cue", "string", "edge|mog2|both -- which occupancy cue decides", default="both"),
            Param("max_frames", "integer", "Frames to sample from a real clip", default=40),
            Param("condition", "string", "clean|harsh_sun|night|shadow", default="clean"),
            Param("enhance", "boolean", "Apply the harsh-conditions stage", default=False),
            Param("seed", "integer", "Seed", default=0)],
)
def run(video=None, stills=None, bays=None, calibration=None, cue="both", max_frames=40,
        condition="clean", enhance=False, seed=0) -> Result:
    truth = None
    if video:
        if not bays:
            raise ValueError("bays is required with a real clip: 'x,y,w,h;x,y,w,h;...'")
        boxes = [tuple(int(v) for v in b.split(",")) for b in bays.split(";")]
        frames = sample_clip(video, max_frames)
    else:
        frames, boxes, truth = synth.parking_clip(30, 8, seed)
    frames = [harsh.degrade(f, condition, seed + i) for i, f in enumerate(frames)]
    if enhance:
        frames = harsh.enhance_clip(frames)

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
    if truth_a is not None:
        clip_kind = "real clip" if video else "synthetic clip"
        summary = f"{clip_kind.capitalize()}: per-bay accuracy {metrics['per_bay_accuracy_pct']}%."
    else:
        summary = f"{metrics['final_occupied']}/{len(boxes)} bays occupied in the last frame."

    # The annotated stills are a second, independent evaluation. They are kept in
    # their own block, never averaged into the clip's numbers: one is a static
    # cue on 30 unrelated car parks, the other is two cues plus smoothing on one
    # scene over time, and a single blended figure would describe neither.
    still_path = Path(stills) if stills else DATASET_JSON
    if stills and not still_path.exists():
        # Only the default location may be absent; an explicit path that is
        # missing must not silently fall back to the synthetic clip alone.
        raise FileNotFoundError(f"stills annotations not found: {still_path}")
    if still_path.exists():
        still = evaluate_still_dataset(still_path, condition=condition, enhance=enhance)
        metrics["stills_evaluation"] = {k: v for k, v in still.items() if k != "per_frame"}
        metrics["clip_evaluation"] = {
            "mode": "synthetic clip" if truth_a is not None and not video else
                    ("real clip" if video else "clip"),
            "cue": cue, "frames": len(frames), "bays": len(boxes),
            "per_bay_accuracy_pct": metrics.get("per_bay_accuracy_pct"),
            "accuracy_pct_by_cue": metrics.get("accuracy_pct_by_cue"),
            "temporal_cues_applicable": True,
        }
        # Real data for this project means the annotated car parks, and only if
        # some were actually scored: a broken import that scored nothing must not
        # be reported (or committed) as a real-data result.
        clip_arm = "clip arm real" if video else "clip arm synthetic"
        metrics["is_real_data"] = still["bays_scored"] > 0
        metrics["data_source"] = (f"aerial car park stills, {still['bays_scored']} annotated bays "
                                  f"over {still['frames_scored']} scenes (real); {clip_arm}")
        r = still["per_bay"]
        # Real data leads; the synthetic clip number follows, labelled as such.
        if not still["bays_scored"]:
            summary = (f"No annotated bays could be scored from {still_path} (images missing, or "
                       f"fewer than 3 bays per frame). " + summary)
        else:
            summary = (f"Real stills: {still['bays_scored']} annotated bays over "
                       f"{still['frames_scored']} car parks, edge cue per-bay accuracy "
                       f"{r['accuracy']:.1%} (sens {r['sensitivity_recall']:.2f} / "
                       f"spec {r['specificity']:.2f}), count MAE {still['occupancy_count_mae']}. "
                       + summary)
    return Result(metrics=metrics, images={"result": last, "chart": chart}, frames=vis, summary=summary)
