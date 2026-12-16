"""Project 10 -- Multi-Exposure HDR Fusion (Tier 2).

Bracket -> linearise -> weighted merge -> tone map. Stretch done: ghost removal
for scenes with slight motion between exposures.
"""
from __future__ import annotations

import cv2
import numpy as np

from cvkit import imaging, viz
from cvkit.registry import Param, Result, register


def scene(seed=0, size=(360, 540)):
    """High-contrast scene: bright sky, deep shadow doorway, mid-tone ground."""
    rng = np.random.default_rng(seed)
    h, w = size
    img = np.full((h, w, 3), (170, 140, 90), np.uint8)
    cv2.rectangle(img, (0, 0), (w, int(h * .38)), (250, 235, 215), -1)             # sky
    cv2.circle(img, (int(w * .8), int(h * .14)), 30, (255, 255, 255), -1)          # sun
    cv2.rectangle(img, (int(w * .1), int(h * .38)), (int(w * .9), h), (120, 150, 175), -1)  # wall
    cv2.rectangle(img, (int(w * .35), int(h * .52)), (int(w * .62), h), (8, 8, 10), -1)    # shadow door
    for i in range(6):                                                              # detail inside the dark
        cv2.rectangle(img, (int(w * .38) + i * 24, int(h * .6)), (int(w * .38) + i * 24 + 14, int(h * .6) + 40),
                      (22 + i * 4, 24 + i * 4, 28 + i * 4), -1)
    for i in range(8):                                                              # detail inside the bright
        cv2.circle(img, (int(w * .15 + i * w * .07), int(h * .2)), 9, (238, 226, 205), -1)
    return np.clip(img.astype(np.float32) + rng.normal(0, 2, img.shape), 0, 255).astype(np.uint8)


def detail_score(img, mask):
    g = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    return float(cv2.Laplacian(g, cv2.CV_64F)[mask].std())


@register(
    id=10, slug="hdr_fusion", title="Multi-Exposure HDR Fusion", tier=2,
    milestone="m2_camera_pipeline",
    problem="Recover detail in both blown highlights and deep shadows.",
    pipeline="bracket -> linearise -> Gaussian-hat weights -> merge -> tone map",
    stretch="Ghost removal under motion between exposures",
    harsh_aware=True,
    params=[Param("folder", "string", "Folder of bracketed exposures, darkest to brightest by filename (omit for synthetic)"),
            Param("stops", "string", "Exposure of each file in EV, e.g. '-2,0,2' (default evenly spaced -2..2)"),
            Param("ghost", "boolean", "Simulate and remove motion ghosting", default=False),
            Param("seed", "integer", "Seed", default=0)],
)
def run(folder=None, stops=None, ghost=False, seed=0) -> Result:
    if folder:
        import glob, os
        paths = sorted(p for e in ("jpg", "jpeg", "png") for p in glob.glob(os.path.join(folder, f"*.{e}")))
        bracket = [cv2.imread(p) for p in paths]
        if len(bracket) < 2 or any(b is None for b in bracket):
            raise ValueError("need at least 2 readable exposures in the folder")
        ev = [float(v) for v in stops.split(",")] if stops else list(np.linspace(-2, 2, len(bracket)))
        if len(ev) != len(bracket):
            raise ValueError(f"{len(bracket)} images but {len(ev)} stops")
        used = imaging.deghost(bracket, reference=len(bracket) // 2) if ghost else bracket
        ldr, _ = imaging.merge_hdr(used, exposure_times=[2.0 ** v for v in ev], align=True)
        mid = bracket[len(bracket) // 2]
        metrics = {"exposures": len(bracket), "clipped_pct_single": round(100 * float(((mid < 3) | (mid > 252)).mean()), 2),
                   "clipped_pct_hdr": round(100 * float(((ldr < 3) | (ldr > 252)).mean()), 2), "ghost_removal": ghost}
        return Result(metrics=metrics, images={"hdr": ldr, "single": mid},
                      frames=[viz.label(b, f"{v:+.1f} EV") for b, v in zip(bracket, ev)] + [viz.label(ldr, "HDR")],
                      summary=f"Clipped pixels {metrics['clipped_pct_single']}% -> {metrics['clipped_pct_hdr']}%.")
    base = scene(seed)
    bracket = imaging.make_bracket(base, stops=(-2.5, 0.0, 2.5), seed=seed)
    if ghost:  # a bright blob moves between exposures
        for i, f in enumerate(bracket):
            cv2.circle(f, (90 + i * 70, 300), 22, (30, 30, 200), -1)
        bracket_used = imaging.deghost(bracket, reference=1)
    else:
        bracket_used = bracket
    ldr, radiance = imaging.merge_hdr(bracket_used, exposure_times=[2 ** -2.5, 1.0, 2 ** 2.5], align=False)

    h, w = base.shape[:2]
    bright = np.zeros((h, w), bool); bright[:int(h * .38), :] = True
    dark = np.zeros((h, w), bool); dark[int(h * .55):, int(w * .38):int(w * .6)] = True
    mid = bracket[1]
    metrics = {"exposures": len(bracket),
               "highlight_detail_single": round(detail_score(mid, bright), 2),
               "highlight_detail_hdr": round(detail_score(ldr, bright), 2),
               "shadow_detail_single": round(detail_score(mid, dark), 2),
               "shadow_detail_hdr": round(detail_score(ldr, dark), 2),
               "clipped_pct_single": round(100 * float(((mid < 3) | (mid > 252)).mean()), 2),
               "clipped_pct_hdr": round(100 * float(((ldr < 3) | (ldr > 252)).mean()), 2),
               "ghost_removal": ghost}
    row = viz.grid([viz.label(b, f"{s:+.1f} EV") for b, s in zip(bracket, (-2.5, 0, 2.5))] +
                   [viz.label(ldr, "HDR merge")], cols=2)
    return Result(metrics=metrics, images={"bracket": row, "hdr": ldr, "single": mid},
                  frames=[viz.label(b, f"{s:+.1f} EV") for b, s in zip(bracket, (-2.5, 0, 2.5))] + [viz.label(ldr, "HDR")],
                  summary=f"Clipped pixels {metrics['clipped_pct_single']}% -> {metrics['clipped_pct_hdr']}%.")
