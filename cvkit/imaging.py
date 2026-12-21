"""ISP and HDR -- the light half of the camera pipeline (Labs 9-10)."""

from __future__ import annotations

import cv2
import numpy as np

ISP_STAGES = ("raw", "black_level", "demosaic", "white_balance", "gamma")


def simulate_bayer(bgr: np.ndarray, pattern: str = "RGGB",
                   black_level: int = 16, noise_sigma: float = 2.0,
                   seed: int = 0) -> np.ndarray:
    """Turn an ordinary photo back into a RAW-like single-channel Bayer frame.

    Lets the ISP demo ship with sample data in the repo instead of needing real
    RAW files, which the brief explicitly allows ("simulated-Bayer").
    """
    rng = np.random.default_rng(seed)
    h, w = bgr.shape[:2]
    h -= h % 2
    w -= w % 2
    img = bgr[:h, :w].astype(np.float32)
    b, g, r = img[..., 0], img[..., 1], img[..., 2]
    raw = np.zeros((h, w), np.float32)
    # Place each channel where the named pattern puts it in the top-left 2x2.
    chan = {"R": r, "G": g, "B": b}
    if pattern not in ("RGGB", "BGGR", "GRBG", "GBRG"):
        raise ValueError(f"unknown Bayer pattern {pattern!r}")
    for k, (dy, dx) in enumerate(((0, 0), (0, 1), (1, 0), (1, 1))):
        raw[dy::2, dx::2] = chan[pattern[k]][dy::2, dx::2]
    raw = raw ** 2.2 / (255.0 ** 1.2)          # undo display gamma -> linear
    raw = raw + black_level + rng.normal(0, noise_sigma, raw.shape)
    return np.clip(raw, 0, 255).astype(np.uint8)


# OpenCV names a Bayer conversion after the 2x2 block starting at pixel (1, 1),
# not (0, 0), so a sensor whose top-left 2x2 reads R G / G B ("RGGB") needs
# COLOR_BayerBG2BGR. Using the same-named code swaps red and blue.
BAYER_CODES = {"RGGB": cv2.COLOR_BayerBG2BGR, "BGGR": cv2.COLOR_BayerRG2BGR,
               "GRBG": cv2.COLOR_BayerGB2BGR, "GBRG": cv2.COLOR_BayerGR2BGR}


def isp_pipeline(raw: np.ndarray, black_level: int = 16, gamma: float = 2.2,
                 pattern: str = "RGGB", white_level: int | None = None) -> dict[str, np.ndarray]:
    """Run the mini-ISP and return the image *after every stage*.

    Returning the intermediates is what makes project 11's stage slider possible
    without re-running the pipeline per stage.
    """
    from .harsh import gray_world_white_balance

    stages: dict[str, np.ndarray] = {}
    if pattern not in BAYER_CODES:
        raise ValueError(f"unknown Bayer pattern {pattern!r}; use one of {sorted(BAYER_CODES)}")
    if raw.ndim != 2:
        raise ValueError("a RAW Bayer frame is a single-channel 2-D array")
    white = float(white_level if white_level is not None else (255 if raw.dtype == np.uint8 else raw.max()))
    if white <= black_level:
        raise ValueError(f"white level {white} must be above the black level {black_level}")
    stages["raw"] = cv2.cvtColor(np.clip(raw.astype(np.float32) * 255.0 / white, 0, 255).astype(np.uint8),
                                 cv2.COLOR_GRAY2BGR)

    sub = np.clip(raw.astype(np.float32) - black_level, 0, None)
    sub = sub * 255.0 / (white - black_level)              # restore full scale, no per-image stretch
    black = np.clip(sub, 0, 255).astype(np.uint8)
    stages["black_level"] = cv2.cvtColor(black, cv2.COLOR_GRAY2BGR)

    demos = cv2.cvtColor(black, BAYER_CODES[pattern])
    stages["demosaic"] = demos
    stages["white_balance"] = gray_world_white_balance(demos)

    lin = stages["white_balance"].astype(np.float32) / 255.0
    stages["gamma"] = np.clip((lin ** (1.0 / gamma)) * 255.0, 0, 255).astype(np.uint8)
    return stages


def make_bracket(bgr: np.ndarray, stops=(-2.0, 0.0, 2.0), seed: int = 0) -> list[np.ndarray]:
    """Synthesise an exposure bracket from one image, with clipping and noise.

    Dark frames get more read noise and bright frames clip, which is exactly the
    behaviour an HDR merge has to cope with.
    """
    rng = np.random.default_rng(seed)
    lin = (bgr.astype(np.float32) / 255.0) ** 2.2
    out = []
    for stop in stops:
        exposed = lin * (2.0 ** stop)
        noise = rng.normal(0, 0.004 / max(2.0 ** stop, 0.05), exposed.shape)
        srgb = np.clip(exposed + noise, 0, 1) ** (1 / 2.2)
        out.append((srgb * 255).astype(np.uint8))
    return out


def merge_hdr(bracket: list[np.ndarray], exposure_times=None,
              align: bool = True, tonemap_gamma: float = 2.2):
    """Weighted radiance merge + tone map, returning ``(ldr, radiance)``.

    Implemented as an explicit linearise/weight/merge rather than a one-line call
    so the weighting -- de-emphasise pixels near 0 and 255 in each exposure --
    is visible, which is the point of the brief.
    """
    if align:
        aligner = cv2.createAlignMTB()
        bracket = list(bracket)
        aligner.process(bracket, bracket)

    n = len(bracket)
    times = np.array(exposure_times if exposure_times is not None
                     else [2.0 ** s for s in np.linspace(-2, 2, n)], np.float32)

    num = np.zeros(bracket[0].shape, np.float32)
    den = np.zeros(bracket[0].shape, np.float32)
    for img, t in zip(bracket, times):
        z = img.astype(np.float32) / 255.0
        lin = z ** 2.2
        w = np.exp(-12.0 * (z - 0.5) ** 2)       # Gaussian hat: trust mid-tones
        num += w * (lin / t)
        den += w
    radiance = num / np.maximum(den, 1e-6)

    tm = cv2.createTonemapReinhard(gamma=tonemap_gamma, intensity=0.0,
                                   light_adapt=0.9, color_adapt=0.0)
    ldr = np.clip(tm.process(radiance.astype(np.float32)) * 255, 0, 255).astype(np.uint8)
    return ldr, radiance


def deghost(bracket: list[np.ndarray], reference: int = 1) -> list[np.ndarray]:
    """Project 10's stretch goal: suppress motion ghosts before merging.

    Pixels whose exposure-normalised brightness disagrees with the reference
    frame are replaced by the reference, so a person walking through the bracket
    does not smear across the merge.
    """
    ref = bracket[reference].astype(np.float32)
    ref_n = ref / max(ref.mean(), 1e-6)
    out = []
    for i, img in enumerate(bracket):
        if i == reference:
            out.append(img)
            continue
        cur = img.astype(np.float32)
        cur_n = cur / max(cur.mean(), 1e-6)
        diff = np.abs(cur_n - ref_n).mean(axis=2)
        moving = cv2.GaussianBlur((diff > 0.35).astype(np.float32), (0, 0), 3)[..., None]
        scale = cur.mean() / max(ref.mean(), 1e-6)
        out.append(np.clip(cur * (1 - moving) + ref * scale * moving, 0, 255).astype(np.uint8))
    return out
