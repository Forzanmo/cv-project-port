"""The harsh-conditions layer.

Projects 9, 10 and 11 of the catalog are about fixing bad light: white balance,
local contrast, HDR, the ISP. Instead of leaving them as three standalone demos,
this module exposes them as a *preprocessing stage every other project can turn
on*, plus the matching degradations so the same project can be measured with the
stage on and off under the same simulated conditions.

That pairing is what the CI scoreboard reports: for each project, the headline
metric under `clean`, `harsh_sun`, `night` and `shadow`, each with and without
`enhance()`. The delta is the robustness result.
"""

from __future__ import annotations

import cv2
import numpy as np

CONDITIONS = ("clean", "harsh_sun", "night", "shadow", "low_contrast")


# --------------------------------------------------------------------------- #
# Enhancement (the fix)
# --------------------------------------------------------------------------- #

def gray_world_white_balance(bgr: np.ndarray) -> np.ndarray:
    """Classic gray-world assumption: scale each channel to a common mean."""
    img = bgr.astype(np.float32)
    means = img.reshape(-1, 3).mean(axis=0)
    target = means.mean()
    scale = target / np.maximum(means, 1e-6)
    return np.clip(img * scale, 0, 255).astype(np.uint8)


def clahe_luminance(bgr: np.ndarray, clip: float = 2.5, grid: int = 8) -> np.ndarray:
    """Local contrast on L only, so colour is untouched."""
    lab = cv2.cvtColor(bgr, cv2.COLOR_BGR2LAB)
    l, a, b = cv2.split(lab)
    l = cv2.createCLAHE(clipLimit=clip, tileGridSize=(grid, grid)).apply(l)
    return cv2.cvtColor(cv2.merge([l, a, b]), cv2.COLOR_LAB2BGR)


def gamma_correct(bgr: np.ndarray, gamma: float = 1.0) -> np.ndarray:
    if abs(gamma - 1.0) < 1e-3:
        return bgr
    lut = np.clip(((np.arange(256) / 255.0) ** (1.0 / gamma)) * 255.0, 0, 255)
    return cv2.LUT(bgr, lut.astype(np.uint8))


def shadow_flatten(bgr: np.ndarray, sigma: int = 41) -> np.ndarray:
    """Divide out a heavily blurred copy: removes slow illumination gradients.

    This is the single most useful trick for a document or ID photographed half
    in sun and half in shade -- the text survives, the shadow boundary does not.
    """
    blur = cv2.GaussianBlur(bgr, (0, 0), sigma)
    flat = cv2.divide(bgr.astype(np.float32), np.maximum(blur, 1).astype(np.float32))
    flat = flat / max(flat.max(), 1e-6) * 255.0
    return np.clip(flat, 0, 255).astype(np.uint8)


# A frame is enhanced only when it is dark or flat. The robustness table showed
# the stage hurting well-exposed and sunny frames (white balance shifts colour
# cues, CLAHE boosts texture) and helping dark and flat ones.
DARK_MEAN_L = 75.0     # mean L* (0-255) below this: dark
FLAT_RANGE_L = 40.0    # 5th-95th percentile spread of L* below this: flat


def needs_enhancement(bgr: np.ndarray) -> bool:
    """True when the frame is dark or has very little tonal range."""
    L = cv2.cvtColor(bgr, cv2.COLOR_BGR2LAB)[..., 0].astype(np.float32)
    p5, p95 = np.percentile(L, (5, 95))
    return bool(L.mean() < DARK_MEAN_L or (p95 - p5) < FLAT_RANGE_L)


def enhance(bgr: np.ndarray, strength: str = "standard", force: bool = False) -> np.ndarray:
    """The stage every project can switch on.

    ``light``    white balance only.
    ``standard`` white balance + CLAHE (the catalog's project-9 recipe).
    ``full``     + shadow flattening, for mixed sun/shade frames.

    For ``light`` and ``standard``, frames that are neither dark nor flat are
    returned unchanged unless ``force`` is set; see :func:`needs_enhancement`.
    ``full`` is never gated: it targets mixed sun/shade frames, which are
    usually neither. For video use :func:`enhance_clip`, which decides once.
    """
    if strength != "full" and not force and not needs_enhancement(bgr):
        return bgr.copy()
    out = gray_world_white_balance(bgr)
    if strength == "light":
        return out
    out = clahe_luminance(out)
    if strength == "full":
        out = cv2.addWeighted(out, 0.6, shadow_flatten(out), 0.4, 0)
    return out


def enhance_clip(frames, strength: str = "standard"):
    """Enhance a whole clip or none of it, decided from the median frame.

    Deciding per frame would let a clip near the threshold flicker between
    enhanced and raw frames, which background subtraction reads as motion.
    """
    frames = list(frames)
    if not frames:
        return frames
    on = needs_enhancement(np.median(np.stack(frames[::max(len(frames) // 15, 1)]), axis=0).astype(np.uint8))
    return [enhance(f, strength, force=True) if on else f.copy() for f in frames]


# --------------------------------------------------------------------------- #
# Degradation (the test)
# --------------------------------------------------------------------------- #

def degrade(bgr: np.ndarray, condition: str, seed: int = 0) -> np.ndarray:
    """Simulate an Egyptian-outdoor failure mode, reproducibly."""
    if condition == "clean":
        return bgr.copy()
    rng = np.random.default_rng(seed)
    h, w = bgr.shape[:2]
    img = bgr.astype(np.float32)

    if condition == "harsh_sun":
        # blown highlight falling across the frame + a warm colour cast
        yy, xx = np.mgrid[0:h, 0:w]
        cx, cy = w * 0.3, h * 0.2
        glare = np.exp(-(((xx - cx) ** 2 + (yy - cy) ** 2) / (2 * (0.45 * w) ** 2)))
        # Overexposure is mostly a gain, plus veiling glare from the lens. Keeping
        # it partly multiplicative means contrast is crushed but not erased --
        # which is the realistic case, and the one enhancement can recover from.
        img = img * (1.0 + 0.85 * glare[..., None]) + (55.0 * glare)[..., None]
        img *= np.array([0.88, 0.98, 1.12], np.float32)  # BGR: warm
    elif condition == "night":
        img *= 0.28
        img += rng.normal(0, 7.0, img.shape).astype(np.float32)
        img *= np.array([1.15, 1.0, 0.85], np.float32)  # cool/blue cast
    elif condition == "shadow":
        yy, xx = np.mgrid[0:h, 0:w]
        mask = (xx + yy * 0.6 > w * 0.55).astype(np.float32)
        mask = cv2.GaussianBlur(mask, (0, 0), w * 0.02)
        img *= (1.0 - 0.62 * mask)[..., None]
    elif condition == "low_contrast":
        img = img * 0.45 + 95.0
    else:
        raise ValueError(f"unknown condition {condition!r}")

    return np.clip(img, 0, 255).astype(np.uint8)
