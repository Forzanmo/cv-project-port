"""Lab 12b -- background subtraction methods, scored against known masks.

Question. MOG2, KNN, plain frame differencing or a running-average background --
which actually recovers the moving objects, and what happens when an object stops?

Method. Render a fixed-camera clip in which every moving object's mask is known
for every frame, including one object that parks halfway through and stays. Score
each method by foreground IoU against those masks, overall and separately for the
object that stops.

The stopped object is the whole reason this lab exists, and it splits the ranking
in two. KNN wins on overall IoU but has lost the parked object completely by the
last frame; a slow running average scores lower overall yet still holds most of it.
So "which background subtractor is best" has no answer without saying best at what
-- and in a car park or at a junction, the question that matters is the one about
the object that stopped, because that is the occupied bay a model reports as empty.
"""
from __future__ import annotations

import cv2
import numpy as np

from cvkit import metrics as M, viz
from cvkit.registry import Result
from labs import Lab

LAB = Lab(number=12, slug="background_subtraction", title="Background subtraction methods compared",
          milestone="m4_motion_segmentation",
          question="Which background model recovers moving objects, and what happens when one stops?",
          method="rendered fixed-camera clip with known per-frame masks, including an object that parks; foreground IoU per method",
          headline="best_method_overall")

METHODS = ("mog2", "knn", "frame_diff", "running_average")

# The band a comparison against this lab's IoU figures should allow. The worst
# run-to-run spread measured here was 0.0015 (KNN, 8 runs, fixed seed, threads
# pinned); this is an order of magnitude above it, so a test using it fails on a
# real regression and not on OpenCV's bookkeeping.
IOU_TOLERANCE = 0.02


def clip(n: int = 40, size=(320, 520), seed: int = 0):
    """``(frames, masks, stopped_masks)``. One object stops at the halfway frame."""
    rng = np.random.default_rng(seed)
    h, w = size
    bg = np.full((h, w, 3), (96, 100, 104), np.uint8)
    cv2.rectangle(bg, (0, 0), (w, int(h * 0.3)), (130, 128, 122), -1)
    for _ in range(40):                                   # static clutter and texture
        x, y = int(rng.integers(0, w)), int(rng.integers(int(h * 0.3), h))
        cv2.circle(bg, (x, y), int(rng.integers(2, 6)), tuple(int(c) for c in rng.integers(70, 130, 3)), -1)

    movers = [{"x0": -60.0, "y": h * 0.55, "vx": 14.0, "stops": False},
              {"x0": w + 40.0, "y": h * 0.75, "vx": -11.0, "stops": False},
              {"x0": 30.0, "y": h * 0.40, "vx": 9.0, "stops": True}]
    stop_at = n // 2
    frames, masks, stopped = [], [], []
    for t in range(n):
        img = bg.copy()
        mask = np.zeros((h, w), np.uint8)
        stop_mask = np.zeros((h, w), np.uint8)
        for i, mv in enumerate(movers):
            step = min(t, stop_at) if mv["stops"] else t
            x = mv["x0"] + mv["vx"] * step
            box = (int(x), int(mv["y"]), 58, 34)
            # Luminance, not just hue, has to differ from the background: the
            # first version of this lab picked tones that happened to be
            # isoluminant with the tarmac, and the two grayscale methods scored
            # 0.000 IoU for a reason that had nothing to do with the method.
            tone = ((20, 30, 40), (210, 205, 200), (45, 150, 235))[i]
            cv2.rectangle(img, (box[0], box[1]), (box[0] + box[2], box[1] + box[3]), tone, -1)
            cv2.rectangle(mask, (box[0], box[1]), (box[0] + box[2], box[1] + box[3]), 255, -1)
            if mv["stops"] and t > stop_at:
                cv2.rectangle(stop_mask, (box[0], box[1]), (box[0] + box[2], box[1] + box[3]), 255, -1)
        img = np.clip(img.astype(np.float32) + rng.normal(0, 3, img.shape), 0, 255).astype(np.uint8)
        frames.append(img)
        masks.append(mask > 0)
        stopped.append(stop_mask > 0)
    return frames, masks, stopped


def foreground(frames, method: str):
    """Per-frame foreground masks from one method."""
    out = []
    if method in ("mog2", "knn"):
        sub = (cv2.createBackgroundSubtractorMOG2(history=len(frames), varThreshold=24,
                                                  detectShadows=False) if method == "mog2"
               else cv2.createBackgroundSubtractorKNN(history=len(frames), dist2Threshold=400.0,
                                                      detectShadows=False))
        for f in frames:
            out.append(sub.apply(f))
    elif method == "frame_diff":
        prev = None
        for f in frames:
            g = cv2.cvtColor(f, cv2.COLOR_BGR2GRAY)
            if prev is None:
                out.append(np.zeros_like(g))
            else:
                diff = cv2.absdiff(g, prev)
                out.append((diff > 18).astype(np.uint8) * 255)
            prev = g
    else:                                   # running average background
        acc = cv2.cvtColor(frames[0], cv2.COLOR_BGR2GRAY).astype(np.float32)
        for f in frames:
            g = cv2.cvtColor(f, cv2.COLOR_BGR2GRAY).astype(np.float32)
            diff = cv2.absdiff(g, acc)
            out.append((diff > 18).astype(np.uint8) * 255)
            cv2.accumulateWeighted(g, acc, 0.05)
    clean = np.ones((5, 5), np.uint8)
    return [cv2.morphologyEx(cv2.morphologyEx(m, cv2.MORPH_OPEN, clean),
                             cv2.MORPH_CLOSE, np.ones((9, 9), np.uint8)) > 0 for m in out]


def score_once(frames, masks, stopped, method: str, warmup: int) -> dict:
    """One scoring pass of one method."""
    preds = foreground(frames, method)
    ious = [M.iou(p, m) for p, m in list(zip(preds, masks))[warmup:]]
    # Recall on the parked object only: of its pixels, how many are still
    # called foreground after it stopped moving.
    rec = [float((p & s).sum() / s.sum()) for p, s in list(zip(preds, stopped))[warmup:]
           if s.any()]
    return {
        "mean_iou": float(np.mean(ious)),
        "stopped_object_recall": float(np.mean(rec)) if rec else None,
        "stopped_object_recall_final_frame": float(rec[-1]) if rec else None,
    }


def run(n_frames: int = 40, seed: int = 0, repeats: int = 5) -> Result:
    """Score every method, repeating each run to measure its own repeatability.

    Why repeats
    -----------
    Three of these four methods are bit-reproducible: the same clip gives the
    same IoU to every decimal place, run after run. OpenCV's
    ``createBackgroundSubtractorKNN`` is not. Measured over 8 runs on a fixed
    seed it produced 5 distinct mean-IoU values spanning 0.0005, and forcing
    ``cv2.setNumThreads(1)`` did not remove it -- it widened to 0.0015 over 7
    distinct values. The
    variation is inside OpenCV's KNN sample bookkeeping, not in this lab and not
    in thread scheduling, so it cannot be seeded away from here.

    What this does about it
    -----------------------
    Rather than quote one run and hope, every method is run ``repeats`` times and
    the report carries the mean, the spread and the per-run values. The headline
    number is the **mean**, never the best: picking the best run is how a method
    gets credit for its luckiest draw. ``IOU_TOLERANCE`` below is the band a
    comparison against these numbers should allow, set an order of magnitude
    above the worst spread actually observed, and the test suite uses it rather
    than asserting equality that would flake.
    """
    frames, masks, stopped = clip(n_frames, seed=seed)
    warmup = 3            # no model can know the background from frame 0
    metrics: dict = {"frames": n_frames, "warmup_frames_excluded": warmup,
                     "stops_at_frame": n_frames // 2, "methods": list(METHODS),
                     "repeats": repeats}
    results, repeatability = {}, {}
    for method in METHODS:
        runs = [score_once(frames, masks, stopped, method, warmup) for _ in range(repeats)]
        ious = [r["mean_iou"] for r in runs]
        recs = [r["stopped_object_recall"] for r in runs if r["stopped_object_recall"] is not None]
        finals = [r["stopped_object_recall_final_frame"] for r in runs
                  if r["stopped_object_recall_final_frame"] is not None]
        results[method] = {
            # the mean over repeats, not the best run
            "mean_iou": round(float(np.mean(ious)), 4),
            "stopped_object_recall": round(float(np.mean(recs)), 4) if recs else None,
            "stopped_object_recall_final_frame": round(float(np.mean(finals)), 4) if finals else None,
        }
        spread = float(max(ious) - min(ious))
        repeatability[method] = {
            "runs": repeats,
            "mean_iou_min": round(float(min(ious)), 6),
            "mean_iou_max": round(float(max(ious)), 6),
            "mean_iou_spread": round(spread, 6),
            "mean_iou_std": round(float(np.std(ious)), 6),
            "distinct_values": len(set(round(v, 6) for v in ious)),
            "bit_reproducible": spread == 0.0,
            "per_run_mean_iou": [round(float(v), 6) for v in ious],
        }
    metrics["by_method"] = results
    metrics["repeatability"] = repeatability
    worst = max(repeatability, key=lambda k: repeatability[k]["mean_iou_spread"])
    metrics["least_reproducible_method"] = worst
    metrics["worst_spread_observed"] = repeatability[worst]["mean_iou_spread"]
    metrics["iou_tolerance"] = IOU_TOLERANCE
    metrics["reproducibility_note"] = (
        f"{sum(1 for v in repeatability.values() if v['bit_reproducible'])} of {len(METHODS)} "
        f"methods are bit-reproducible. {worst} is not: spread "
        f"{repeatability[worst]['mean_iou_spread']:.6f} over {repeats} runs on a fixed seed. "
        f"This comes from OpenCV's KNN implementation, survives cv2.setNumThreads(1), and cannot "
        f"be seeded from this lab. Headline figures are means over the repeats, never the best "
        f"run; compare against them with a tolerance of {IOU_TOLERANCE}.")
    best = max(results, key=lambda k: results[k]["mean_iou"])
    metrics["best_method_overall"] = best
    metrics["best_iou"] = results[best]["mean_iou"]
    best_stop = max(results, key=lambda k: results[k]["stopped_object_recall"] or 0.0)
    metrics["best_method_for_stopped_object"] = best_stop
    metrics["same_winner_both_ways"] = bool(best == best_stop)

    t = n_frames - 1
    frames_vis = [viz.label(frames[t], f"frame {t}")]
    for method in METHODS:
        pred = foreground(frames, method)[t]
        frames_vis.append(viz.label(viz.bgr((pred * 255).astype(np.uint8)),
                                    f"{method} IoU {M.iou(pred, masks[t]):.2f}"))
    return Result(metrics=metrics, images={"panel": viz.grid(frames_vis, cols=3)}, frames=frames_vis,
                  summary=f"Best overall IoU: {best} at {metrics['best_iou']:.3f}"
                          f" (mean of {repeats} runs, not the best of them). On the object that "
                          f"parks, recall after it stops is "
                          + ", ".join(f"{k} {v['stopped_object_recall']:.2f}" for k, v in results.items())
                          + f". {sum(1 for v in repeatability.values() if v['bit_reproducible'])} of "
                          + f"{len(METHODS)} methods are bit-reproducible; {worst} is not, varying by "
                          + f"{metrics['worst_spread_observed']:.6f} IoU across runs on a fixed seed.")
