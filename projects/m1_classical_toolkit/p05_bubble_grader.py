"""Project 5 -- Automated Bubble-Sheet Exam Grader (Tier 1).

Rectify via four corner markers -> adaptive threshold -> bubble grid -> fill
ratio per bubble -> compare with the answer key -> score + per-question
facility. Stretch done: sheets with multiple or ambiguous marks are flagged for
manual review instead of being silently mis-graded.
"""
from __future__ import annotations

import cv2
import numpy as np

from cvkit import classical, geometry, harsh, synth, viz
from cvkit.registry import Param, Result, register

SHEET_W = 420


def find_markers(img):
    """Four dark filled squares at the sheet corners -> ordered corner points."""
    gray = classical.to_gray(img)
    blur = cv2.GaussianBlur(gray, (5, 5), 0)
    th = cv2.adaptiveThreshold(blur, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY_INV, 41, 10)
    cnts, _ = cv2.findContours(th, cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)
    h, w = gray.shape
    cands = []
    for c in cnts:
        a = cv2.contourArea(c)
        x, y, bw, bh = cv2.boundingRect(c)
        if 0.0003 * h * w < a < 0.02 * h * w and 0.7 < bw / max(bh, 1) < 1.4 and a / (bw * bh) > 0.8:
            cands.append((x + bw / 2, y + bh / 2, a))
    if len(cands) < 4:
        return None
    cands = sorted(cands, key=lambda t: -t[2])[:4]
    return geometry.order_corners(np.float32([[c[0], c[1]] for c in cands]))


def grade_sheet(img, key, choices=4, fill_thresh=0.45, ambiguous_gap=0.18):
    corners = find_markers(img)
    if corners is None:
        return None
    n = len(key)
    pad, step = 70, 56
    sheet_h = pad * 2 + n * step
    # markers sit at (26,26) inset; map their centres to those sheet coordinates
    dst = np.float32([[26, 26], [SHEET_W - 26, 26], [SHEET_W - 26, sheet_h - 26], [26, sheet_h - 26]])
    H = cv2.getPerspectiveTransform(corners, dst)
    flat = cv2.warpPerspective(img, H, (SHEET_W, sheet_h))
    gray = cv2.GaussianBlur(classical.to_gray(flat), (5, 5), 0)
    bw = cv2.adaptiveThreshold(gray, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY_INV, 31, 10)

    answers, flags, ratios = [], [], []
    vis = flat.copy()
    for q in range(n):
        y = pad + q * step
        fills = []
        for c in range(choices):
            x = 110 + c * 70
            m = np.zeros(bw.shape, np.uint8)
            cv2.circle(m, (x, y), 12, 255, -1)
            fills.append(cv2.countNonZero(cv2.bitwise_and(bw, m)) / max(cv2.countNonZero(m), 1))
        fills = np.array(fills)
        ratios.append(fills)
        marked = np.where(fills > fill_thresh)[0]
        order = np.argsort(fills)[::-1]
        ambiguous = len(marked) > 1 or (len(marked) == 1 and fills[order[0]] - fills[order[1]] < ambiguous_gap)
        if len(marked) == 0:
            answers.append(None); flags.append("blank")
        elif ambiguous:
            answers.append(None); flags.append("ambiguous")
        else:
            answers.append(int(marked[0])); flags.append("ok")
        for c in range(choices):
            x = 110 + c * 70
            col = viz.GREEN if answers[-1] == c and answers[-1] == key[q] else \
                  viz.RED if answers[-1] == c else (160, 160, 160)
            cv2.circle(vis, (x, y), 20, col, 2)
    return {"answers": answers, "flags": flags, "ratios": np.array(ratios), "flat": flat, "vis": vis}


def score(answers, key):
    correct = [a == k for a, k in zip(answers, key)]
    return int(sum(correct)), correct


@register(
    id=5, slug="bubble_grader", title="Automated Bubble-Sheet Exam Grader", tier=1,
    milestone="m1_classical_toolkit",
    problem="Grade photographed multiple-choice sheets and report item analysis.",
    pipeline="corner-marker homography -> adaptive threshold -> fill ratio -> answer key -> score + facility",
    stretch="Flag multiple/ambiguous marks for manual review",
    harsh_aware=True,
    params=[Param("image", "image", "Photo of a filled sheet printed from scripts/make_bubble_sheet.py (omit for synthetic)"),
            Param("folder", "string", "Folder of sheet photos to grade together"),
            Param("answer_key", "string", "Correct answers as comma-separated 0-based choice indices, e.g. 0,2,1,3,... (required for real sheets)"),
            Param("n_sheets", "integer", "Synthetic sheets to grade for item analysis", default=12),
            Param("condition", "string", "clean|harsh_sun|night|shadow", default="clean"),
            Param("enhance", "boolean", "Apply the harsh-conditions stage", default=False),
            Param("seed", "integer", "Seed", default=0)],
)
def run(image=None, folder=None, answer_key=None, n_sheets=12, condition="clean", enhance=False, seed=0) -> Result:
    rng = np.random.default_rng(seed)
    key = [int(k) for k in str(answer_key).split(",")] if answer_key else [int(k) for k in rng.integers(0, 4, 10)]
    sheets = []
    if image or folder:
        if not answer_key:
            raise ValueError("answer_key is required when grading real sheets, e.g. answer_key='0,2,1,3,0,1,2,3,0,1'")
        import glob, os
        paths = [image] if image else sorted(p for e in ("jpg", "jpeg", "png") for p in glob.glob(os.path.join(folder, f"*.{e}")))
        for pth in paths:
            im = cv2.imread(pth)
            if im is None:
                raise FileNotFoundError(pth)
            sheets.append((im, None))
    else:
        for i in range(n_sheets):
            scene, marks, _, _ = synth.bubble_sheet(seed * 100 + i, answer_key=key)
            sheets.append((scene, marks))

    per_q = np.zeros(len(key))
    graded, review, scores, agree, total_bubbles, last = 0, 0, [], 0, 0, None
    for scene, marks in sheets:
        scene = harsh.degrade(scene, condition, seed)
        scene = harsh.enhance(scene) if enhance else scene
        res = grade_sheet(scene, key)
        if res is None:
            review += 1
            continue
        s, correct = score(res["answers"], key)
        graded += 1
        scores.append(s)
        per_q += np.array(correct, float)
        review += int(any(f != "ok" for f in res["flags"]))
        if marks is not None:
            agree += sum(a == m for a, m in zip(res["answers"], marks))
            total_bubbles += len(marks)
        last = res
    metrics = {"sheets_graded": graded, "sheets_flagged_for_review": review,
               "mean_score": round(float(np.mean(scores)), 2) if scores else 0,
               "out_of": len(key), "condition": condition, "enhanced": enhance}
    if total_bubbles:
        metrics["mark_reading_accuracy_pct"] = round(100 * agree / total_bubbles, 2)
    if graded:
        metrics["item_facility"] = [round(float(v) / graded, 2) for v in per_q]
    imgs = {"result": last["vis"], "flat": last["flat"]} if last else {}
    return Result(metrics=metrics, images=imgs, frames=[last["flat"], last["vis"]] if last else [],
                  summary=f"Graded {graded} sheets, mean {metrics['mean_score']}/{len(key)}"
                          + (f", mark accuracy {metrics['mark_reading_accuracy_pct']}%." if total_bubbles else "."))
