"""Lab 1 -- filtering and image pyramids.

Question. Does a separable Gaussian built by hand match OpenCV's, and does a
Laplacian pyramid actually reconstruct the image it was built from?

Both are checkable claims rather than pictures, so both are checked: the filter
against ``cv2.GaussianBlur`` and the pyramid against its own input. A pyramid that
does not reconstruct is the usual sign that the expand step and the reduce step
disagree about rounding, and it is invisible if you only look at the thumbnails.
"""
from __future__ import annotations

import cv2
import numpy as np

from cvkit import synth, viz
from cvkit.registry import Result
from labs import Lab

LAB = Lab(number=1, slug="filtering_pyramids", title="Filtering and image pyramids",
          milestone="m1_classical_toolkit",
          question="Does a hand-built separable Gaussian match OpenCV, and does a Laplacian pyramid reconstruct?",
          method="1-D kernel applied twice vs cv2.GaussianBlur; reduce/expand pyramid rebuilt and compared",
          headline="reconstruction_psnr_db")


def gaussian_kernel_1d(sigma: float) -> np.ndarray:
    """A 1-D Gaussian, radius 3 sigma, normalised to sum 1."""
    radius = max(int(round(3 * sigma)), 1)
    x = np.arange(-radius, radius + 1, dtype=np.float64)
    k = np.exp(-(x ** 2) / (2 * sigma ** 2))
    return k / k.sum()


def separable_blur(img: np.ndarray, sigma: float) -> np.ndarray:
    """Blur by two 1-D passes. Separability is the whole point of the lab:
    O(2r) multiplies per pixel instead of O(r^2) for the same result."""
    k = gaussian_kernel_1d(sigma)
    out = cv2.filter2D(img.astype(np.float32), -1, k.reshape(1, -1), borderType=cv2.BORDER_REFLECT_101)
    out = cv2.filter2D(out, -1, k.reshape(-1, 1), borderType=cv2.BORDER_REFLECT_101)
    return out


def laplacian_pyramid(img: np.ndarray, levels: int = 4):
    """``(laplacians, smallest_gaussian)``. Each laplacian is the detail lost in
    one reduce step, kept as float so nothing is clipped on the way down."""
    cur = img.astype(np.float32)
    laps, gauss = [], cur
    for _ in range(levels):
        down = cv2.pyrDown(gauss)
        up = cv2.pyrUp(down, dstsize=(gauss.shape[1], gauss.shape[0]))
        laps.append(gauss - up)
        gauss = down
    return laps, gauss


def collapse_pyramid(laps, smallest) -> np.ndarray:
    """Rebuild the original from the pyramid, largest detail level last."""
    cur = smallest
    for lap in reversed(laps):
        cur = cv2.pyrUp(cur, dstsize=(lap.shape[1], lap.shape[0])) + lap
    return cur


def psnr(a: np.ndarray, b: np.ndarray) -> float:
    mse = float(((a.astype(np.float64) - b.astype(np.float64)) ** 2).mean())
    return 99.0 if mse < 1e-9 else float(10 * np.log10(255.0 ** 2 / mse))


def run(sigma: float = 2.0, levels: int = 4, seed: int = 0) -> Result:
    img, _ = synth.document_photo(seed)
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

    mine = separable_blur(gray, sigma)
    theirs = cv2.GaussianBlur(gray, (0, 0), sigma, borderType=cv2.BORDER_REFLECT_101).astype(np.float32)
    max_abs = float(np.abs(mine - theirs).max())

    # Also compare the kernels themselves. OpenCV picks its own radius from sigma
    # and rounds the taps, so the images differ by a little over 1/255 even when
    # the maths is right -- comparing the taps separates "my maths is wrong" from
    # "OpenCV truncated its kernel somewhere else than I did".
    k_mine = gaussian_kernel_1d(sigma)
    k_cv = cv2.getGaussianKernel(len(k_mine), sigma).ravel()
    kernel_diff = float(np.abs(k_mine - k_cv).max())

    laps, smallest = laplacian_pyramid(gray, levels)
    rebuilt = collapse_pyramid(laps, smallest)
    recon_psnr = psnr(np.clip(rebuilt, 0, 255), gray)

    metrics = {
        "sigma": sigma, "levels": levels,
        "kernel_taps": int(len(gaussian_kernel_1d(sigma))),
        "max_abs_diff_vs_opencv": round(max_abs, 3),
        "mean_abs_diff_vs_opencv": round(float(np.abs(mine - theirs).mean()), 4),
        "max_kernel_tap_diff_vs_opencv": round(kernel_diff, 6),
        # 2/255 on the image: the two differ only by kernel truncation and
        # rounding, not by the filter they implement.
        "matches_opencv": bool(max_abs <= 2.0 and kernel_diff <= 1e-3),
        "reconstruction_psnr_db": round(recon_psnr, 2),
        "pyramid_sizes": [list(l.shape[:2]) for l in laps] + [list(smallest.shape[:2])],
    }
    frames = [viz.label(viz.bgr(np.clip(mine, 0, 255).astype(np.uint8)), f"separable blur sigma={sigma}")]
    frames += [viz.label(viz.bgr(np.clip(np.abs(l) * 4, 0, 255).astype(np.uint8)), f"laplacian L{i}")
               for i, l in enumerate(laps)]
    frames.append(viz.label(viz.bgr(np.clip(rebuilt, 0, 255).astype(np.uint8)),
                            f"collapsed, PSNR {recon_psnr:.1f} dB"))
    return Result(metrics=metrics,
                  images={"blur": viz.bgr(np.clip(mine, 0, 255).astype(np.uint8)),
                          "panel": viz.grid(frames, cols=3)},
                  frames=frames,
                  summary=f"Separable Gaussian matches cv2.GaussianBlur to {max_abs:.2f}/255 "
                          f"(kernel taps within {kernel_diff:.1e}); "
                          f"{levels}-level Laplacian pyramid reconstructs at {recon_psnr:.1f} dB.")
