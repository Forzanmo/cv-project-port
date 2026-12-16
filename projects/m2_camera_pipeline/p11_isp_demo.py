"""Project 11 -- Build-Your-Own-ISP Demo (Tier 2).

Black level -> demosaic -> white balance -> gamma, returning the image after
every stage so a slider can step through them (the Gradio app does exactly that).
Stretch: side by side against the phone's own JPEG of the same scene.

About the comparison
--------------------
The honest version of the stretch goal needs two files of one scene: the RAW the
sensor produced and the JPEG the phone's own ISP produced from it. Pass
``phone_jpeg=`` to compare against a real one. With only ``image=`` there is one
file, and it is both the source of the simulated Bayer frame and the reference --
so PSNR then measures round-trip loss through our own pipeline, not our ISP
against the phone's. ``comparison_reference`` says which of the two ran.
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
            Param("phone_jpeg", "image", "The phone's own JPEG of the same shot, for a real side-by-side"),
            Param("black_level", "integer", "Sensor black level", default=16),
            Param("gamma", "number", "Display gamma", default=2.2),
            Param("seed", "integer", "Seed", default=0)],
)
def run(image=None, phone_jpeg=None, black_level=16, gamma=2.2, seed=0) -> Result:
    if image:
        ref = cv2.imread(image)
        if ref is None:
            raise FileNotFoundError(image)
    else:
        ref, _, _ = synth.panorama_set(1, seed)
        ref = ref[0]
    raw = imaging.simulate_bayer(ref, black_level=black_level, seed=seed)
    stages = imaging.isp_pipeline(raw, black_level=black_level, gamma=gamma)
    out = stages["gamma"]

    # Compare against the phone's own JPEG when one is supplied; otherwise against
    # the source, and say so.
    if phone_jpeg:
        comparison = cv2.imread(phone_jpeg)
        if comparison is None:
            raise FileNotFoundError(phone_jpeg)
        if comparison.shape[:2] != ref.shape[:2]:
            comparison = cv2.resize(comparison, (ref.shape[1], ref.shape[0]))
        ref_label, ref_kind = "phone JPEG", "the phone's own JPEG of the same shot"
    else:
        comparison = ref
        ref_label = "source image"
        ref_kind = ("the source image, which is also what the Bayer frame was simulated from "
                    "(round-trip loss, not a comparison against a phone ISP)")

    h, w = min(out.shape[0], comparison.shape[0]), min(out.shape[1], comparison.shape[1])
    a, b = out[:h, :w].astype(np.float32), comparison[:h, :w].astype(np.float32)
    mse = float(((a - b) ** 2).mean())
    psnr = 99.0 if mse < 1e-9 else float(10 * np.log10(255.0 ** 2 / mse))
    from skimage.metrics import structural_similarity
    ssim = float(structural_similarity(cv2.cvtColor(out[:h, :w], cv2.COLOR_BGR2GRAY),
                                       cv2.cvtColor(comparison[:h, :w], cv2.COLOR_BGR2GRAY)))
    metrics = {"stages": list(stages), "psnr_vs_reference_db": round(psnr, 2),
               "ssim_vs_reference": round(ssim, 4), "comparison_reference": ref_kind,
               "phone_jpeg_supplied": bool(phone_jpeg),
               "black_level": black_level, "gamma": gamma}
    frames = [viz.label(stages[k], f"{i + 1}. {k}") for i, k in enumerate(stages)]
    side = viz.grid([viz.label(out, "our ISP"), viz.label(comparison, ref_label)], cols=2)
    return Result(metrics=metrics, images={**stages, "comparison": side}, frames=frames,
                  summary=f"ISP output vs {ref_label}: PSNR {metrics['psnr_vs_reference_db']} dB, "
                          f"SSIM {metrics['ssim_vs_reference']}.")
