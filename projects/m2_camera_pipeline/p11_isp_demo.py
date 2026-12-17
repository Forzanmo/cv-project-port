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


def load_raw(path):
    """Read real Bayer data. Returns ``(mosaic, black_level, white_level, pattern)``;
    the last three are None when the file does not say."""
    path = str(path)
    if path.lower().endswith(".npy"):
        arr = np.load(path, allow_pickle=False)
        if arr.ndim != 2:
            raise ValueError(f"{path} holds a {arr.ndim}-D array; a Bayer mosaic is 2-D")
        return arr, None, None, None
    if path.lower().endswith((".dng", ".nef", ".cr2", ".arw")):
        try:
            import rawpy
        except ImportError as exc:
            raise RuntimeError("reading camera RAW files needs `pip install rawpy`; "
                               "or save the mosaic as a .npy array") from exc
        with rawpy.imread(path) as rp:
            mosaic = rp.raw_image_visible.copy()
            desc = rp.color_desc.decode()
            pat = "".join(desc[i] for i in rp.raw_pattern.flatten()).replace("G2", "G")
            return (mosaic, int(np.mean(rp.black_level_per_channel)), int(rp.white_level),
                    pat if pat in imaging.BAYER_CODES else None)
    raise ValueError(f"unsupported RAW file {path}: use .npy or a camera RAW with rawpy")


@register(
    id=11, slug="isp_demo", title="Build-Your-Own-ISP Demo", tier=2,
    milestone="m2_camera_pipeline",
    problem="Show every stage of a camera's image signal processor.",
    pipeline="black level -> demosaic -> white balance -> gamma",
    stretch="Side-by-side against the phone's own JPEG",
    harsh_aware=True,
    params=[Param("image", "image", "Photo to treat as ground truth, mosaiced to RAW (omit for synthetic)"),
            Param("phone_jpeg", "image", "The phone's own JPEG of the same shot, for a real side-by-side"),
            Param("raw", "string", "Real RAW Bayer data: a .npy 2-D array, or a .dng if rawpy is installed"),
            Param("pattern", "string", "Bayer pattern of the RAW: RGGB|BGGR|GRBG|GBRG", default="RGGB"),
            Param("white_level", "integer", "Sensor white level of the RAW (default: dtype max for 8-bit, else data max)"),
            Param("black_level", "integer", "Sensor black level", default=16),
            Param("gamma", "number", "Display gamma", default=2.2),
            Param("seed", "integer", "Seed", default=0)],
)
def run(image=None, phone_jpeg=None, raw=None, pattern="RGGB", white_level=None,
        black_level=16, gamma=2.2, seed=0) -> Result:
    if raw:
        return _run_real_raw(raw, phone_jpeg, pattern, white_level, black_level, gamma)
    if image:
        ref = cv2.imread(image)
        if ref is None:
            raise FileNotFoundError(image)
    else:
        ref, _, _ = synth.panorama_set(1, seed)
        ref = ref[0]
    mosaic = imaging.simulate_bayer(ref, black_level=black_level, seed=seed)
    stages = imaging.isp_pipeline(mosaic, black_level=black_level, gamma=gamma)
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
               "phone_jpeg_supplied": bool(phone_jpeg), "input": "simulated Bayer from an RGB image",
               "black_level": black_level, "gamma": gamma}
    frames = [viz.label(stages[k], f"{i + 1}. {k}") for i, k in enumerate(stages)]
    side = viz.grid([viz.label(out, "our ISP"), viz.label(comparison, ref_label)], cols=2)
    return Result(metrics=metrics, images={**stages, "comparison": side}, frames=frames,
                  summary=f"ISP output vs {ref_label}: PSNR {metrics['psnr_vs_reference_db']} dB, "
                          f"SSIM {metrics['ssim_vs_reference']}.")


def _run_real_raw(raw, phone_jpeg, pattern, white_level, black_level, gamma) -> Result:
    """The ISP on a real sensor mosaic, compared with the phone's JPEG when given."""
    mosaic, file_black, file_white, file_pattern = load_raw(raw)
    black = file_black if file_black is not None else black_level
    white = white_level if white_level is not None else file_white
    pat = file_pattern or pattern
    stages = imaging.isp_pipeline(mosaic, black_level=black, gamma=gamma, pattern=pat, white_level=white)
    out = stages["gamma"]
    metrics = {"stages": list(stages), "input": "real RAW Bayer mosaic", "raw_shape": list(mosaic.shape),
               "raw_dtype": str(mosaic.dtype), "pattern": pat, "black_level": black,
               "white_level": white if white is not None else int(mosaic.max()), "gamma": gamma,
               "phone_jpeg_supplied": bool(phone_jpeg), "is_real_data": True}
    images = dict(stages)
    summary = f"Real RAW ({pat}, {mosaic.shape[1]}x{mosaic.shape[0]}) through the ISP."
    if phone_jpeg:
        comparison = cv2.imread(str(phone_jpeg))
        if comparison is None:
            raise FileNotFoundError(phone_jpeg)
        comparison = cv2.resize(comparison, (out.shape[1], out.shape[0]), interpolation=cv2.INTER_AREA)
        from skimage.metrics import structural_similarity
        mse = float(((out.astype(np.float32) - comparison.astype(np.float32)) ** 2).mean())
        metrics["psnr_vs_phone_jpeg_db"] = round(99.0 if mse < 1e-9 else float(10 * np.log10(255.0 ** 2 / mse)), 2)
        metrics["ssim_vs_phone_jpeg"] = round(float(structural_similarity(
            cv2.cvtColor(out, cv2.COLOR_BGR2GRAY), cv2.cvtColor(comparison, cv2.COLOR_BGR2GRAY))), 4)
        metrics["comparison_note"] = ("phone JPEG resized to the RAW frame; the phone also crops, "
                                      "denoises and tone-maps, so this is a side-by-side, not a target")
        images["comparison"] = viz.grid([viz.label(out, "our ISP"), viz.label(comparison, "phone JPEG")], cols=2)
        summary += f" vs phone JPEG: PSNR {metrics['psnr_vs_phone_jpeg_db']} dB, SSIM {metrics['ssim_vs_phone_jpeg']}."
    frames = [viz.label(stages[k], f"{i + 1}. {k}") for i, k in enumerate(stages)]
    return Result(metrics=metrics, images=images, frames=frames, summary=summary)
