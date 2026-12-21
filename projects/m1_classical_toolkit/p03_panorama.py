"""Project 3 -- Landmark & Campus Panorama Stitcher (Tier 1).

SIFT/ORB -> ratio test -> RANSAC homography -> inverse warping -> feather blend,
across N images. Stretch goal done: automatic pairwise ordering, so shuffled
photos still stitch left-to-right.
"""
from __future__ import annotations

import cv2
import numpy as np

from cvkit import classical, geometry, synth, viz
from cvkit.registry import Param, Result, register


def pair_homography(a, b, detector="SIFT", ratio=0.75):
    """H mapping b -> a, with inlier statistics."""
    kp_a, kp_b, good, n_raw = classical.match_features(a, b, detector, ratio)
    if len(good) < 8:
        return None, 0, len(good), n_raw, kp_a, kp_b, good, None
    pa = np.float32([kp_a[m.queryIdx].pt for m in good])
    pb = np.float32([kp_b[m.trainIdx].pt for m in good])
    H, mask, inliers = geometry.homography_ransac(pb, pa)
    return H, inliers, len(good), n_raw, kp_a, kp_b, good, mask


def order_images(images, detector="SIFT"):
    """Recover left-to-right order from pairwise match strength alone."""
    n = len(images)
    score = np.zeros((n, n))
    for i in range(n):
        for j in range(i + 1, n):
            _, inl, *_ = pair_homography(images[i], images[j], detector)
            score[i, j] = score[j, i] = inl
    # greedy chain: start from the image with the weakest best-neighbour (an end)
    best = score.max(axis=1)
    start = int(np.argmin(best))
    order, used = [start], {start}
    while len(order) < n:
        nxt = max((j for j in range(n) if j not in used), key=lambda j: score[order[-1], j])
        order.append(nxt)
        used.add(nxt)
    # orientation: decide with the sign of the mean horizontal shift
    H, *_ = pair_homography(images[order[0]], images[order[1]], detector)
    if H is not None and H[0, 2] < 0:
        order.reverse()
    return order, score


def feather_weight(h, w):
    y = np.minimum(np.arange(h), np.arange(h)[::-1]).astype(np.float32) + 1
    x = np.minimum(np.arange(w), np.arange(w)[::-1]).astype(np.float32) + 1
    return np.outer(y, x) / (y.max() * x.max())


def stitch(images, detector="SIFT"):
    """Chain homographies to the middle image, warp, feather-blend."""
    n = len(images)
    mid = n // 2
    Hs = [np.eye(3)] * n
    inliers = []
    for i in range(mid - 1, -1, -1):
        H, inl, *_ = pair_homography(images[i + 1], images[i], detector)
        if H is None:
            return None, inliers
        Hs[i] = Hs[i + 1] @ H
        inliers.append(inl)
    for i in range(mid + 1, n):
        H, inl, *_ = pair_homography(images[i - 1], images[i], detector)
        if H is None:
            return None, inliers
        Hs[i] = Hs[i - 1] @ H
        inliers.append(inl)

    allc = np.vstack([geometry.warp_bounds(im.shape, H) for im, H in zip(images, Hs)])
    x0, y0 = np.floor(allc.min(axis=0)).astype(int)
    x1, y1 = np.ceil(allc.max(axis=0)).astype(int)
    T = np.array([[1, 0, -x0], [0, 1, -y0], [0, 0, 1]], np.float64)
    size = (x1 - x0, y1 - y0)
    acc = np.zeros((size[1], size[0], 3), np.float32)
    wsum = np.zeros((size[1], size[0]), np.float32)
    for im, H in zip(images, Hs):
        warped = cv2.warpPerspective(im, T @ H, size).astype(np.float32)
        w = cv2.warpPerspective(feather_weight(*im.shape[:2]), T @ H, size)
        acc += warped * w[..., None]
        wsum += w
    pano = (acc / np.maximum(wsum, 1e-6)[..., None]).astype(np.uint8)
    return pano, inliers


@register(
    id=3, slug="panorama_stitcher", title="Landmark & Campus Panorama Stitcher", tier=1,
    milestone="m1_classical_toolkit",
    problem="Stitch an N-photo panorama into one wide image.",
    pipeline="SIFT/ORB -> ratio test -> RANSAC homography -> inverse warp -> feather blend",
    stretch="N-image stitching with automatic pairwise ordering",
    params=[Param("folder", "string", "Folder of overlapping photos (omit for synthetic set)"),
            Param("detector", "string", "SIFT or ORB", default="SIFT"),
            Param("n_images", "integer", "Number of synthetic views", default=4),
            Param("shuffle", "boolean", "Shuffle input to test auto-ordering", default=True),
            Param("seed", "integer", "Seed", default=0)],
)
def run(folder: str | None = None, detector: str = "SIFT", n_images: int = 4,
        shuffle: bool = True, seed: int = 0) -> Result:
    import glob, os
    truth_order = None
    if folder:
        paths = sorted(p for e in ("jpg", "jpeg", "png") for p in glob.glob(os.path.join(folder, f"*.{e}")))
        images = [cv2.imread(p) for p in paths]
    else:
        images, _, _ = synth.panorama_set(n_images, seed)
    idx = list(range(len(images)))
    if shuffle:
        np.random.default_rng(seed).shuffle(idx)
        images = [images[i] for i in idx]
    order, score = order_images(images, detector)
    ordered = [images[i] for i in order]
    pano, inliers = stitch(ordered, detector)

    recovered = [idx[i] for i in order]
    ok_order = recovered == sorted(recovered) or recovered == sorted(recovered)[::-1]
    metrics = {"n_images": len(images), "detector": detector,
               "order_recovered": bool(ok_order) if shuffle and not folder else "n/a",
               "min_ransac_inliers": int(min(inliers)) if inliers else 0}
    if pano is None:
        return Result(metrics=metrics, summary="Stitching failed: too few matches.")
    metrics["panorama_size"] = f"{pano.shape[1]}x{pano.shape[0]}"

    kp_a, kp_b, good, n_raw = classical.match_features(ordered[0], ordered[1], detector)
    _, inl, ngood, nraw, *_ = pair_homography(ordered[0], ordered[1], detector)
    metrics["ratio_test_kept_pct"] = round(100 * ngood / max(nraw, 1), 1)
    metrics["ransac_inlier_pct"] = round(100 * inl / max(ngood, 1), 1)
    match_vis = cv2.drawMatches(ordered[0], kp_a, ordered[1], kp_b, good[:60], None,
                                matchColor=(0, 255, 0),  # fixed colour: default is random
                                flags=cv2.DrawMatchesFlags_NOT_DRAW_SINGLE_POINTS)
    return Result(metrics=metrics, images={"panorama": pano, "matches": match_vis,
                                           "inputs": viz.grid(images, cols=len(images))},
                  frames=[viz.label(viz.grid(images[:k + 1], cols=k + 1), f"{k + 1}/{len(images)}")
                          for k in range(len(images))] + [pano],
                  summary=f"Stitched {len(images)} images to {metrics['panorama_size']}, "
                          f"RANSAC inliers {metrics['ransac_inlier_pct']}%.")
