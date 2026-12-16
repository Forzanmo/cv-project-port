"""Project 17 -- Hajj/Umrah Crowd Density Estimator (Tier 3).

Classical edge/texture-density baseline -> learned density regression on patch
features -> density heat map with a safe/caution/overcrowded threshold. Stretch
done: track the *rate of increase* over a video, the more actionable signal.

Patch-level regression: the image is cut into a grid, each cell's features are
mapped to a head count by Ridge regression, and the cell counts sum to the total.
Real ShanghaiTech Part B in ``data/shanghaitech`` would supply (image, head-points)
pairs; the synthetic generator supplies the same shape of data.
"""
from __future__ import annotations

import cv2
import numpy as np

from cvkit import classical, datasets, learn, metrics as M, synth, viz
from cvkit.registry import Param, Result, register

GRID = (6, 8)       # rows, cols
THRESH = {"caution": 0.45, "overcrowded": 0.75}   # fraction of the reference max density


def cell_slices(shape, grid=GRID):
    h, w = shape[:2]
    gh, gw = h // grid[0], w // grid[1]
    return [(r, c, slice(r * gh, (r + 1) * gh), slice(c * gw, (c + 1) * gw))
            for r in range(grid[0]) for c in range(grid[1])]


def cell_counts(heads, shape, grid=GRID):
    h, w = shape[:2]
    gh, gw = h // grid[0], w // grid[1]
    counts = np.zeros(grid)
    for x, y in heads:
        r, c = min(y // gh, grid[0] - 1), min(x // gw, grid[1] - 1)
        counts[r, c] += 1
    return counts


def cell_features(img):
    out = []
    for _, _, ys, xs in cell_slices(img.shape):
        cell = img[ys, xs]
        g = cv2.cvtColor(cell, cv2.COLOR_BGR2GRAY)
        edges = classical.auto_canny(cell)
        dark = (g < 80).astype(np.uint8)
        n_cc, _, st, _ = cv2.connectedComponentsWithStats(dark)
        areas = st[1:, 4] if n_cc > 1 else np.array([0])
        # head-sized dark blobs; a merged blob counts as area / typical head area
        blobs = float(np.sum(np.maximum(1, np.round(areas / 40.0))[areas >= 12])) if n_cc > 1 else 0.0
        out.append([edges.mean() / 255.0, g.std() / 64.0, float(cv2.Laplacian(g, cv2.CV_64F).var()) / 500.0,
                    dark.mean(), lbp_energy(g), blobs / 10.0, areas.sum() / 400.0])
    return np.array(out, np.float32)


def lbp_energy(g):
    h = learn.lbp_histogram(g)
    return float(1.0 - h[:-1].max())


def level(density_frac):
    return "overcrowded" if density_frac >= THRESH["overcrowded"] else \
           "caution" if density_frac >= THRESH["caution"] else "safe"


@register(
    id=17, slug="crowd_density", title="Hajj/Umrah Crowd Density Estimator", tier=3,
    milestone="m4_motion_segmentation",
    problem="Estimate crowd density and flag overcrowding from an elevated view.",
    pipeline="edge/texture baseline -> patch density regression -> heat map + safe/caution/overcrowded",
    stretch="Rate of increase over time, not just the instantaneous count",
    needs_dataset="ShanghaiTech Part B (data/shanghaitech) -- synthetic crowd used otherwise",
    params=[Param("n_train", "integer", "Training scenes", default=200),
            Param("seed", "integer", "Seed", default=0)],
)
def run(n_train=200, seed=0) -> Result:
    real_train = datasets.shanghaitech_b("train", n_train, seed=seed)
    real_test = datasets.shanghaitech_b("test", 40, seed=seed) if real_train else None
    if real_train and real_test:
        source, is_real = "ShanghaiTech Part B (real)", True
        train_imgs = [im for im, _ in real_train]
        train_cnts = [cell_counts(pts, im.shape).ravel() for im, pts in real_train]
        test_set = [(im, len(pts)) for im, pts in real_test]
    else:
        source, is_real = "synthetic crowd (ShanghaiTech not found)", False
        rng = np.random.default_rng(seed)
        train_imgs, train_cnts = [], []
        for i in range(n_train):
            n = int(rng.integers(30, 260))
            img, t = synth.crowd_scene(n, seed=100 + i)
            train_imgs.append(img)
            train_cnts.append(cell_counts(t["heads"], img.shape).ravel())
        test_set = []
        for k, n in enumerate([60, 110, 160, 210] * 3):
            img, t = synth.crowd_scene(n, seed=900 + k)
            test_set.append((img, t["count"]))

    X = np.vstack([cell_features(im) for im in train_imgs])
    y = np.concatenate(train_cnts)
    from sklearn.linear_model import Ridge
    reg = Ridge(alpha=1.0).fit(X, y)

    pred_c, true_c, base_c = [], [], []
    # baseline: one global coefficient from mean edge density only
    base_coef = float(np.sum(y) / max(np.sum(X[:, 0]), 1e-6))
    for img, count in test_set:
        f = cell_features(img)
        pred_c.append(float(np.clip(reg.predict(f), 0, None).sum()))
        base_c.append(float(base_coef * f[:, 0].sum()))
        true_c.append(count)
    metrics = {"data_source": source, "is_real_data": is_real,
               "baseline_mae": round(M.mae(base_c, true_c), 2), "learned_mae": round(M.mae(pred_c, true_c), 2),
               "baseline_rmse": round(M.rmse(base_c, true_c), 2), "learned_rmse": round(M.rmse(pred_c, true_c), 2),
               "mean_true_count": round(float(np.mean(true_c)), 1), "n_test_scenes": len(true_c),
               "n_train_scenes": len(train_imgs)}

    # density map + threshold on one scene
    img, true_n = test_set[-1]
    dens = np.clip(reg.predict(cell_features(img)), 0, None).reshape(GRID)
    ref_max = max(np.max(y), 1)
    frac = float(dens.max() / ref_max)
    status = level(frac)
    hm = viz.heatmap(dens, size=(img.shape[1], img.shape[0]), alpha_on=img)
    hm = viz.label(hm, f"{status.upper()}  est {dens.sum():.0f} / true {true_n}", (10, 26),
                   {"safe": viz.GREEN, "caution": viz.YELLOW, "overcrowded": viz.RED}[status])

    # rate-of-increase: scenes ordered by true count stand in for a growing crowd
    ordered = sorted(test_set, key=lambda t: t[1])
    pick = [ordered[int(i)] for i in np.linspace(0, len(ordered) - 1, 10)]
    series, vis_frames = [], []
    for f_img, _ in pick:
        dm = np.clip(reg.predict(cell_features(f_img)), 0, None).reshape(GRID)
        series.append(float(dm.sum()))
        rate = (series[-1] - series[-2]) if len(series) > 1 else 0.0
        v = viz.heatmap(dm, size=(f_img.shape[1], f_img.shape[0]), alpha_on=f_img)
        vis_frames.append(viz.label(v, f"est {series[-1]:.0f}   {rate:+.0f}/step", (10, 26), viz.YELLOW))
    rates = np.diff(series)
    metrics.update({"density_status_example": status, "peak_cell_density_frac": round(frac, 2),
                    "max_rate_of_increase_per_step": round(float(rates.max()), 1),
                    "rate_alert": bool(rates.max() > 0.5 * np.mean(series))})
    tag = "" if is_real else "[synthetic crowd] "
    return Result(metrics=metrics, images={"heatmap": hm}, frames=vis_frames,
                  summary=tag + f"MAE baseline {metrics['baseline_mae']} -> learned {metrics['learned_mae']} "
                          f"(mean true count {metrics['mean_true_count']}); example scene {status}.")
