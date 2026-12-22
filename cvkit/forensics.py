"""Hand-made manipulation-artefact features for project 15.

An ImageNet backbone describes what a picture shows. A spliced face differs in how
the pixels were produced: noise level, high-frequency energy, texture and colour
that change across the splice. These features measure that, on a full-size image,
both over the whole frame and as a contrast between regions of it.

Encoding control
----------------
The Yonsei fakes were not all saved with the JPEG settings of the real photos (240
of 960 use another quantization table; every real photo uses one table). A feature
that reads compression can then separate the classes by file format. ``harmonise``
puts every image through the same resample and the same JPEG encode before any
feature is taken, which removes the original 8x8 grid and gives all files one table.
It cannot remove every trace of an earlier, coarser compression, so results are also
reported by the file's original table.
"""
from __future__ import annotations

import cv2
import numpy as np

GRID = 4
SIDE = 448


def quant_signature(path):
    """Sum of each JPEG quantization table, or None when the file is not a JPEG."""
    from PIL import Image
    with Image.open(path) as im:
        tables = getattr(im, "quantization", None)
        return tuple(int(sum(tables[k])) for k in sorted(tables)) if tables else None


def harmonise(img, side=SIDE, quality=90):
    """Resample to ``side`` and re-encode, so every image has the same last JPEG step."""
    small = cv2.resize(img, (side, side), interpolation=cv2.INTER_AREA)
    ok, buf = cv2.imencode(".jpg", small, [cv2.IMWRITE_JPEG_QUALITY, quality])
    if not ok:
        raise ValueError("JPEG encode failed")
    return cv2.imdecode(buf, cv2.IMREAD_COLOR)


def _spread(cells):
    """Mean, standard deviation and range over the grid cells, per feature column."""
    return np.concatenate([cells.mean(0), cells.std(0), cells.max(0) - cells.min(0)])


def _cells(channel_stack):
    """(H, W, C) -> (GRID*GRID, C) cell means."""
    h, w = channel_stack.shape[:2]
    ch, cw = h // GRID, w // GRID
    a = channel_stack[:ch * GRID, :cw * GRID].reshape(GRID, ch, GRID, cw, -1)
    return a.mean((1, 3)).reshape(GRID * GRID, -1)


def dct_features(ycc):
    """Log mean magnitude of the 64 block-DCT coefficients of each channel."""
    out = []
    h, w = (ycc.shape[0] // 8) * 8, (ycc.shape[1] // 8) * 8
    from scipy.fft import dctn
    for c in range(3):
        blocks = ycc[:h, :w, c].reshape(h // 8, 8, w // 8, 8).transpose(0, 2, 1, 3)
        co = np.abs(dctn(blocks, axes=(2, 3), norm="ortho"))
        out.append(np.log1p(co.mean((0, 1))).ravel())
    return np.concatenate(out)


def residual_features(ycc):
    """High-pass residual energy and tail weight per channel, with its variation over the face."""
    k2 = np.array([[-1, 2, -1], [2, -4, 2], [-1, 2, -1]], np.float32) / 4
    maps = []
    for c in range(3):
        r = np.abs(cv2.filter2D(ycc[:, :, c], cv2.CV_32F, k2))
        maps += [r, np.minimum(r, 2.0), (r > 6).astype(np.float32)]
    return _spread(np.log1p(_cells(np.stack(maps, -1))))


def spectrum_features(y, bins=24):
    """Radially averaged log power spectrum, normalised to its first bin."""
    win = np.outer(np.hanning(y.shape[0]), np.hanning(y.shape[1]))
    p = np.abs(np.fft.fftshift(np.fft.fft2((y - y.mean()) * win))) ** 2
    yy, xx = np.indices(p.shape)
    r = np.hypot(yy - p.shape[0] / 2, xx - p.shape[1] / 2)
    idx = np.minimum((r / (min(p.shape) / 2) * bins).astype(int), bins)
    prof = np.bincount(idx.ravel(), p.ravel(), bins + 1) / np.maximum(np.bincount(idx.ravel(), minlength=bins + 1), 1)
    lp = np.log(prof[:bins] + 1e-6)
    return lp[1:] - lp[0]


def lbp_features(y):
    """Uniform LBP histogram at two radii over the frame, and its variation over the grid."""
    from skimage.feature import local_binary_pattern
    g = y.astype(np.uint8)
    out = []
    for pts, rad in ((8, 1), (8, 3)):
        codes = local_binary_pattern(g, pts, rad, method="uniform")
        out.append(_spread(_cells(np.stack([(codes == b).astype(np.float32) for b in range(pts + 2)], -1))))
    return np.concatenate(out)


def colour_features(ycc):
    """Chroma level and chroma spread per cell, and how much they differ over the face."""
    a = ycc[:, :, 1:]
    m = _cells(a)
    s = np.sqrt(np.maximum(_cells(a ** 2) - m ** 2, 0))
    return _spread(np.hstack([m, s]))


GROUPS = ("dct", "residual", "spectrum", "lbp", "colour")


def artefact_features(img):
    """``{group: vector}`` for one BGR image."""
    ycc = cv2.cvtColor(img, cv2.COLOR_BGR2YCrCb).astype(np.float32)
    return {"dct": dct_features(ycc), "residual": residual_features(ycc),
            "spectrum": spectrum_features(ycc[:, :, 0]), "lbp": lbp_features(ycc[:, :, 0]),
            "colour": colour_features(ycc)}
