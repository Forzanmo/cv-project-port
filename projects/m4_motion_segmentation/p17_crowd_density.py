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

from cvkit import classical, learn, metrics as M, synth, viz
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
    params=[Param("n_train", "integer", "Training scenes", default=40),
            Param("seed", "integer", "Seed", default=0)],
)
def run(n_train=40, seed=0) -> Result:
    rng = np.random.default_rng(seed)
    train_imgs, train_cnts = [], []
    for i in range(n_train):
        n = int(rng.integers(30, 260))
        img, t = synth.crowd_scene(n, seed=100 + i)
        train_imgs.append(img)
        train_cnts.append(cell_counts(t["heads"], img.shape).ravel())
    X = np.vstack([cell_features(im) for im in train_imgs])
    y = np.concatenate(train_cnts)
    from sklearn.linear_model import Ridge
    reg = Ridge(alpha=1.0).fit(X, y)

    test_n = [60, 110, 160, 210]
    pred_c, true_c, base_c = [], [], []
    # baseline: one global coefficient from mean edge density only
    base_coef = float(np.sum(y) / max(np.sum(X[:, 0]), 1e-6))
    for k, n in enumerate(test_n * 3):
        img, t = synth.crowd_scene(n, seed=900 + k)
        f = cell_features(img)
        pred_c.append(float(np.clip(reg.predict(f), 0, None).sum()))
        base_c.append(float(base_coef * f[:, 0].sum()))
        true_c.append(t["count"])
    metrics = {"data_source": "synthetic crowd (ShanghaiTech not found)", "is_real_data": False,
               "baseline_mae": round(M.mae(base_c, true_c), 2), "learned_mae": round(M.mae(pred_c, true_c), 2),
               "baseline_rmse": round(M.rmse(base_c, true_c), 2), "learned_rmse": round(M.rmse(pred_c, true_c), 2),
               "n_test_scenes": len(true_c)}

    # density map + threshold on one scene
    img, t = synth.crowd_scene(210, seed=77)
    dens = np.clip(reg.predict(cell_features(img)), 0, None).reshape(GRID)
    ref_max = max(np.max(y), 1)
    frac = float(dens.max() / ref_max)
    status = level(frac)
    hm = viz.heatmap(dens, size=(img.shape[1], img.shape[0]), alpha_on=img)
    hm = viz.label(hm, f"{status.upper()}  est {dens.sum():.0f} / true {t['count']}", (10, 26),
                   {"safe": viz.GREEN, "caution": viz.YELLOW, "overcrowded": viz.RED}[status])

    # rate-of-increase: a growing crowd video
    series, vis_frames = [], []
    for k, n in enumerate(np.linspace(40, 230, 10).astype(int)):
        f_img, ft = synth.crowd_scene(int(n), seed=500 + k)
        est = float(np.clip(reg.predict(cell_features(f_img)), 0, None).sum())
        series.append(est)
        rate = (series[-1] - series[-2]) if len(series) > 1 else 0.0
        v = viz.heatmap(np.clip(reg.predict(cell_features(f_img)), 0, None).reshape(GRID),
                        size=(f_img.shape[1], f_img.shape[0]), alpha_on=f_img)
        vis_frames.append(viz.label(v, f"est {est:.0f}   +{rate:.0f}/step", (10, 26), viz.YELLOW))
    rates = np.diff(series)
    metrics.update({"density_status_example": status, "peak_cell_density_frac": round(frac, 2),
                    "max_rate_of_increase_per_step": round(float(rates.max()), 1),
                    "rate_alert": bool(rates.max() > 0.5 * np.mean(series))})
    return Result(metrics=metrics, images={"heatmap": hm}, frames=vis_frames,
                  summary=f"[synthetic crowd] MAE baseline {metrics['baseline_mae']} -> learned {metrics['learned_mae']}; "
                          f"example scene {status}.")
