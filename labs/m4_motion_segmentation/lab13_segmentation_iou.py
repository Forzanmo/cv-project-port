"""Lab 13 -- segmentation methods compared by IoU and Dice.

Question. On the same scenes, how do Otsu, adaptive thresholding, k-means on
colour, GrabCut and watershed actually compare -- and does the ranking survive a
change in lighting?

Method. Generate scenes whose foreground mask is known exactly (the mask is what
the scene is *drawn from*, so there is no hand-labelling and no label noise), run
every method on each scene, and report mean IoU and Dice per method. Then repeat
under the repo's degradation conditions to see whether the ranking holds.

This table is the thing the portfolio guide asks to be kept in the README, and it
is the reason to prefer generated ground truth here: a hand-traced mask has a few
pixels of slop at every boundary, which is the same size as the difference between
two of these methods.
"""
from __future__ import annotations

import cv2
import numpy as np

from cvkit import harsh, metrics as M, viz
from cvkit.registry import Result
from labs import Lab

LAB = Lab(number=13, slug="segmentation_iou", title="Segmentation methods by IoU and Dice",
          milestone="m4_motion_segmentation",
          question="How do Otsu, adaptive, k-means, GrabCut and watershed compare on the same scenes?",
          method="scenes generated from an exact foreground mask; mean IoU/Dice per method, repeated under harsh conditions",
          headline="best_method")

METHODS = ("otsu", "adaptive", "kmeans", "grabcut", "watershed")


def scene(seed: int = 0, size=(360, 480)):
    """``(image, mask)``: blobs on a textured background, mask known exactly."""
    rng = np.random.default_rng(seed)
    h, w = size
    img = np.zeros((h, w, 3), np.uint8)
    img[:] = (205, 200, 192)
    img = np.clip(img.astype(np.float32) + rng.normal(0, 7, img.shape), 0, 255).astype(np.uint8)
    # A gentle brightness ramp: a flat background would let global Otsu win by
    # default, which is exactly the comparison this lab is meant to avoid faking.
    ramp = np.linspace(-18, 18, w, dtype=np.float32)[None, :, None]
    img = np.clip(img.astype(np.float32) + ramp, 0, 255).astype(np.uint8)

    mask = np.zeros((h, w), np.uint8)
    blobs = []
    for _ in range(int(rng.integers(2, 5))):
        cx, cy = int(rng.integers(70, w - 70)), int(rng.integers(60, h - 60))
        ax, by = int(rng.integers(34, 62)), int(rng.integers(28, 54))
        ang = float(rng.uniform(0, 180))
        cv2.ellipse(mask, (cx, cy), (ax, by), ang, 0, 360, 255, -1)
        blobs.append(((cx, cy), (ax, by), ang))

    # Each blob gets its own tone, and every blob is textured and shaded. A single
    # flat foreground colour makes the task linearly separable, and then Otsu and
    # k-means both score a meaningless IoU of 1.000 -- a saturated table ranks
    # nothing. Here the foreground overlaps the background in brightness, which is
    # the situation these five methods are actually meant to be told apart in.
    fg = np.zeros_like(img)
    for (cx, cy), (ax, by), ang in blobs:
        one = np.zeros((h, w), np.uint8)
        cv2.ellipse(one, (cx, cy), (ax, by), ang, 0, 360, 255, -1)
        tone = rng.integers(55, 212, 3)     # some blobs are as bright as the paper
        shade = np.linspace(0.72, 1.28, by * 2 or 1)
        patch = np.clip(tone[None, None, :].astype(np.float32)
                        * rng.uniform(0.85, 1.15, (h, w, 1)), 0, 255)
        patch += (np.linspace(-22, 22, h)[:, None, None] * shade.mean())
        fg = np.where(one[:, :, None] > 0, np.clip(patch, 0, 255), fg)
    speckle = rng.normal(0, 11, img.shape)
    img = np.where(mask[:, :, None] > 0,
                   np.clip(fg + speckle, 0, 255),
                   img.astype(np.float32)).astype(np.uint8)
    img = cv2.GaussianBlur(img, (3, 3), 0)
    return img, mask > 0


def segment(img: np.ndarray, method: str, seed: int = 0) -> np.ndarray:
    """One method's foreground mask.

    ``seed`` exists for k-means only. ``cv2.kmeans`` draws its initial centres
    from OpenCV's *global* RNG, so without seeding it the method's IoU moves
    between runs and can change the ranking -- it beat GrabCut on clean scenes one
    run and lost to it the next. Every number in this repo is meant to come from a
    run anyone can repeat, so the RNG is pinned here.
    """
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    if method == "otsu":
        _, out = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY_INV | cv2.THRESH_OTSU)
        return out > 0
    if method == "adaptive":
        out = cv2.adaptiveThreshold(cv2.GaussianBlur(gray, (5, 5), 0), 255,
                                    cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY_INV, 51, 8)
        return cv2.morphologyEx(out, cv2.MORPH_CLOSE, np.ones((9, 9), np.uint8)) > 0
    if method == "kmeans":
        cv2.setRNGSeed(seed)
        z = img.reshape(-1, 3).astype(np.float32)
        crit = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 40, 0.5)
        _, labels, centres = cv2.kmeans(z, 2, None, crit, 10, cv2.KMEANS_PP_CENTERS)
        dark = int(np.argmin(centres.sum(axis=1)))       # foreground is the darker cluster
        return (labels.ravel() == dark).reshape(gray.shape)
    if method == "grabcut":
        h, w = gray.shape
        rect = (int(0.04 * w), int(0.04 * h), int(0.92 * w), int(0.92 * h))
        gc = np.zeros(gray.shape, np.uint8)
        cv2.grabCut(img, gc, rect, np.zeros((1, 65), np.float64), np.zeros((1, 65), np.float64),
                    3, cv2.GC_INIT_WITH_RECT)
        return np.isin(gc, (cv2.GC_FGD, cv2.GC_PR_FGD))
    if method == "watershed":
        _, binary = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY_INV | cv2.THRESH_OTSU)
        binary = cv2.morphologyEx(binary, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8), iterations=2)
        dist = cv2.distanceTransform(binary, cv2.DIST_L2, 5)
        _, sure_fg = cv2.threshold(dist, 0.45 * dist.max(), 255, 0)
        sure_fg = sure_fg.astype(np.uint8)
        sure_bg = cv2.dilate(binary, np.ones((3, 3), np.uint8), iterations=5)
        unknown = cv2.subtract(sure_bg, sure_fg)
        _, markers = cv2.connectedComponents(sure_fg)
        markers = markers + 1
        markers[unknown == 255] = 0
        markers = cv2.watershed(img, markers)
        return markers > 1
    raise ValueError(method)


def _table(scenes, seed: int = 0) -> dict:
    """Mean IoU/Dice per method over a list of ``(image, mask)`` pairs."""
    rows = {}
    for method in METHODS:
        ious, dices = [], []
        for i, (img, mask) in enumerate(scenes):
            try:
                pred = segment(img, method, seed=seed * 1000 + i)
            except cv2.error:
                continue
            ious.append(M.iou(pred, mask))
            dices.append(M.dice(pred, mask))
        rows[method] = {"iou": round(float(np.mean(ious)), 4) if ious else None,
                        "dice": round(float(np.mean(dices)), 4) if dices else None,
                        "scenes": len(ious)}
    return rows


def run(n_scenes: int = 8, seed: int = 0) -> Result:
    scenes = [scene(seed * 100 + i) for i in range(n_scenes)]
    clean = _table(scenes, seed)
    metrics: dict = {"n_scenes": n_scenes, "methods": list(METHODS), "clean": clean}

    # Does the ranking survive worse light?
    for condition in ("harsh_sun", "shadow", "night"):
        degraded = [(harsh.degrade(img, condition, i), mask)
                    for i, (img, mask) in enumerate(scenes)]
        metrics[condition] = _table(degraded, seed)

    ranked = sorted((v["iou"] or 0, k) for k, v in clean.items())
    metrics["best_method"] = ranked[-1][1]
    metrics["best_iou"] = ranked[-1][0]
    metrics["ranking_clean"] = [k for _, k in reversed(ranked)]
    metrics["ranking_shadow"] = [k for _, k in sorted(
        ((v["iou"] or 0, k) for k, v in metrics["shadow"].items()), reverse=True)]
    metrics["ranking_stable_under_shadow"] = bool(
        metrics["ranking_clean"][0] == metrics["ranking_shadow"][0])

    img, mask = scenes[0]
    frames = [viz.label(img, "scene"),
              viz.label(viz.bgr((mask * 255).astype(np.uint8)), "ground truth")]
    for method in METHODS:
        pred = segment(img, method, seed=seed * 1000)
        overlay = img.copy()
        overlay[pred & ~mask] = (60, 60, 255)      # false positive
        overlay[~pred & mask] = (255, 160, 60)     # missed
        overlay[pred & mask] = (90, 220, 120)      # hit
        frames.append(viz.label(overlay, f"{method} IoU {M.iou(pred, mask):.3f}"))
    return Result(metrics=metrics, images={"panel": viz.grid(frames, cols=4)}, frames=frames,
                  summary=f"Best on clean scenes: {metrics['best_method']} at IoU "
                          f"{metrics['best_iou']:.3f}. Ranking "
                          f"{'holds' if metrics['ranking_stable_under_shadow'] else 'changes'} "
                          f"under shadow.")
