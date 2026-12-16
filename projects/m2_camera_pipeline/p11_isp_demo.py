"""Project 11 -- Build-Your-Own-ISP Demo (Tier 2).

Black level -> demosaic -> white balance -> gamma, returning the image after
every stage so a slider can step through them (the Gradio app does exactly that).
Stretch done: side-by-side against a 'phone JPEG' of the same scene.
"""
from __future__ import annotations

import cv2
import numpy as np

from cvkit import imaging, synth, viz
from cvkit.registry import Param, Result, register


@register(
    id=11, slug="isp_demo", title="Build-Your-Own-ISP Demo", tier=2,
    milestone="m2_camera_pipeline",
    problem="Show every stage of a camera's image signal processor.",
    pipeline="black level -> demosaic -> white balance -> gamma",
    stretch="Side-by-side against the phone's own JPEG",
    harsh_aware=True,
    params=[Param("image", "image", "Photo to treat as ground truth, mosaiced to RAW (omit for synthetic)"),
            Param("black_level", "integer", "Sensor black level", default=16),
            Param("gamma", "number", "Display gamma", default=2.2),
            Param("seed", "integer", "Seed", default=0)],
)
def run(image=None, black_level=16, gamma=2.2, seed=0) -> Result:
    if image:
        ref = cv2.imread(image)
    else:
        ref, _, _ = synth.panorama_set(1, seed)
        ref = ref[0]
    raw = imaging.simulate_bayer(ref, black_level=black_level, seed=seed)
    stages = imaging.isp_pipeline(raw, black_level=black_level, gamma=gamma)
    out = stages["gamma"]
    h, w = min(out.shape[0], ref.shape[0]), min(out.shape[1], ref.shape[1])
    a, b = out[:h, :w].astype(np.float32), ref[:h, :w].astype(np.float32)
    mse = float(((a - b) ** 2).mean())
    psnr = 99.0 if mse < 1e-9 else float(10 * np.log10(255.0 ** 2 / mse))
    from skimage.metrics import structural_similarity
    ssim = float(structural_similarity(cv2.cvtColor(out[:h, :w], cv2.COLOR_BGR2GRAY),
                                       cv2.cvtColor(ref[:h, :w], cv2.COLOR_BGR2GRAY)))
    metrics = {"stages": list(stages), "psnr_vs_reference_db": round(psnr, 2),
               "ssim_vs_reference": round(ssim, 4), "black_level": black_level, "gamma": gamma}
    frames = [viz.label(stages[k], f"{i + 1}. {k}") for i, k in enumerate(stages)]
    side = viz.grid([viz.label(out, "our ISP"), viz.label(ref, "phone JPEG")], cols=2)
    return Result(metrics=metrics, images={**stages, "comparison": side}, frames=frames,
                  summary=f"ISP output vs reference: PSNR {metrics['psnr_vs_reference_db']} dB, SSIM {metrics['ssim_vs_reference']}.")
