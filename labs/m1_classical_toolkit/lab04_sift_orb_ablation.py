"""Lab 4 -- SIFT and ORB matching, with a ratio-test ablation.

Question. What does Lowe's ratio test actually buy, and at which threshold?

Method. Match two views of the same scene with a known homography between them,
sweep the ratio threshold from 0.5 to 1.0 (1.0 = no test at all), and at each step
report how many matches survive and what fraction of them are geometrically
correct -- "correct" meaning the match maps within a few pixels of where the true
homography sends it. Repeated for SIFT and for ORB.

This is the ablation the portfolio guide asks for, and it is worth doing properly
because the ratio test is usually quoted as a fact ("use 0.75") rather than
measured. Precision and surviving-match count pull in opposite directions, so the
table below is the interesting output, not any single number.
"""
from __future__ import annotations

import cv2
import numpy as np

from cvkit import synth, viz
from cvkit.registry import Result
from labs import Lab

LAB = Lab(number=4, slug="sift_orb_ablation", title="SIFT/ORB matching and ratio-test ablation",
          milestone="m1_classical_toolkit",
          question="What does Lowe's ratio test buy, and at which threshold?",
          method="ratio swept 0.5-1.0 on two views with a known homography; precision = matches within 3 px of the true mapping",
          headline="sift_best_f1_ratio")

RATIOS = (0.5, 0.6, 0.7, 0.75, 0.8, 0.9, 1.0)
INLIER_PX = 3.0


def _views(seed: int):
    """Two overlapping views plus the homography that relates them."""
    images, _, _ = synth.panorama_set(2, seed)
    a, b = images[0], images[1]
    # Recover the true relation once, from a dense, high-quality match set, and
    # use it only as ground truth for scoring -- never inside the ablation.
    sift = cv2.SIFT_create(nfeatures=4000)
    ka, da = sift.detectAndCompute(cv2.cvtColor(a, cv2.COLOR_BGR2GRAY), None)
    kb, db = sift.detectAndCompute(cv2.cvtColor(b, cv2.COLOR_BGR2GRAY), None)
    matcher = cv2.BFMatcher(cv2.NORM_L2)
    pairs = matcher.knnMatch(da, db, k=2)
    good = [m for m, n in pairs if m.distance < 0.7 * n.distance]
    src = np.float32([ka[m.queryIdx].pt for m in good]).reshape(-1, 1, 2)
    dst = np.float32([kb[m.trainIdx].pt for m in good]).reshape(-1, 1, 2)
    H, _ = cv2.findHomography(src, dst, cv2.RANSAC, 3.0)
    return a, b, H


def ablate(a, b, detector: str, H_true) -> list[dict]:
    """One row per ratio threshold for one detector."""
    gray_a = cv2.cvtColor(a, cv2.COLOR_BGR2GRAY)
    gray_b = cv2.cvtColor(b, cv2.COLOR_BGR2GRAY)
    if detector == "SIFT":
        det, norm = cv2.SIFT_create(nfeatures=2000), cv2.NORM_L2
    else:
        det, norm = cv2.ORB_create(nfeatures=2000), cv2.NORM_HAMMING
    ka, da = det.detectAndCompute(gray_a, None)
    kb, db = det.detectAndCompute(gray_b, None)
    if da is None or db is None or len(ka) < 2 or len(kb) < 2:
        return []
    pairs = [p for p in cv2.BFMatcher(norm).knnMatch(da, db, k=2) if len(p) == 2]

    rows = []
    for ratio in RATIOS:
        kept = [m for m, n in pairs if m.distance < ratio * n.distance] if ratio < 1.0 else \
               [m for m, _ in pairs]
        if not kept:
            rows.append({"ratio": ratio, "matches": 0, "precision": 0.0, "correct": 0, "f1": 0.0})
            continue
        src = np.float32([ka[m.queryIdx].pt for m in kept]).reshape(-1, 1, 2)
        dst = np.float32([kb[m.trainIdx].pt for m in kept]).reshape(-1, 1, 2)
        proj = cv2.perspectiveTransform(src, H_true)
        err = np.linalg.norm(proj - dst, axis=2).ravel()
        correct = int((err <= INLIER_PX).sum())
        precision = correct / len(kept)
        # F1 against the largest correct set any threshold achieves, so "keep more
        # matches" and "keep only right matches" are traded off, not just ranked.
        rows.append({"ratio": ratio, "matches": len(kept), "correct": correct,
                     "precision": round(precision, 3), "f1": 0.0})
    best_correct = max((r["correct"] for r in rows), default=0) or 1
    for r in rows:
        recall = r["correct"] / best_correct
        p = r["precision"]
        r["f1"] = round(2 * p * recall / (p + recall), 3) if (p + recall) else 0.0
    return rows


def run(seed: int = 0) -> Result:
    a, b, H_true = _views(seed)
    if H_true is None:
        raise RuntimeError("could not establish a ground-truth homography between the two views")

    tables = {d: ablate(a, b, d, H_true) for d in ("SIFT", "ORB")}
    metrics: dict = {"ratios": list(RATIOS), "inlier_tolerance_px": INLIER_PX}
    for name, rows in tables.items():
        key = name.lower()
        metrics[f"{key}_table"] = rows
        if rows:
            best = max(rows, key=lambda r: r["f1"])
            no_test = next(r for r in rows if r["ratio"] == 1.0)
            metrics[f"{key}_best_f1_ratio"] = best["ratio"]
            metrics[f"{key}_best_f1"] = best["f1"]
            metrics[f"{key}_precision_at_best"] = best["precision"]
            metrics[f"{key}_precision_no_ratio_test"] = no_test["precision"]
            metrics[f"{key}_precision_gain"] = round(best["precision"] - no_test["precision"], 3)

    frames = []
    for name in ("SIFT", "ORB"):
        det = cv2.SIFT_create(800) if name == "SIFT" else cv2.ORB_create(800)
        norm = cv2.NORM_L2 if name == "SIFT" else cv2.NORM_HAMMING
        ka, da = det.detectAndCompute(cv2.cvtColor(a, cv2.COLOR_BGR2GRAY), None)
        kb, db = det.detectAndCompute(cv2.cvtColor(b, cv2.COLOR_BGR2GRAY), None)
        pairs = [p for p in cv2.BFMatcher(norm).knnMatch(da, db, k=2) if len(p) == 2]
        kept = [m for m, n in pairs if m.distance < 0.75 * n.distance][:60]
        frames.append(viz.label(cv2.drawMatches(a, ka, b, kb, kept, None,
                                                matchColor=(0, 255, 0),  # fixed colour: default is random
                                                flags=cv2.DrawMatchesFlags_NOT_DRAW_SINGLE_POINTS),
                                f"{name}, ratio 0.75: {len(kept)} matches"))

    sift_line = (f"SIFT precision {metrics.get('sift_precision_no_ratio_test', 0):.0%} with no ratio test "
                 f"-> {metrics.get('sift_precision_at_best', 0):.0%} at ratio "
                 f"{metrics.get('sift_best_f1_ratio')}")
    orb_line = (f"ORB {metrics.get('orb_precision_no_ratio_test', 0):.0%} -> "
                f"{metrics.get('orb_precision_at_best', 0):.0%} at ratio {metrics.get('orb_best_f1_ratio')}")
    return Result(metrics=metrics, images={"panel": viz.grid(frames, cols=1)}, frames=frames,
                  summary=f"{sift_line}; {orb_line}.")
