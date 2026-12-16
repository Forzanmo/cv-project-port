"""Drawing, panels and demo GIFs.

The portfolio guide asks for a 20-second demo GIF per repo; ``save_gif`` is how
every project produces one from the frames it returns, so CI can regenerate them.
"""

from __future__ import annotations

import os

import cv2
import numpy as np

GREEN, RED, BLUE, YELLOW, WHITE = ((80, 220, 100), (60, 60, 230), (235, 160, 60),
                                  (70, 215, 240), (255, 255, 255))


def bgr(img: np.ndarray) -> np.ndarray:
    return cv2.cvtColor(img, cv2.COLOR_GRAY2BGR) if img.ndim == 2 else img


def label(img: np.ndarray, text: str, org=(10, 28), color=WHITE,
          scale: float = 0.7, thick: int = 2) -> np.ndarray:
    out = bgr(img).copy()
    cv2.putText(out, text, org, cv2.FONT_HERSHEY_SIMPLEX, scale, (0, 0, 0), thick + 3, cv2.LINE_AA)
    cv2.putText(out, text, org, cv2.FONT_HERSHEY_SIMPLEX, scale, color, thick, cv2.LINE_AA)
    return out


def draw_quad(img: np.ndarray, pts: np.ndarray, color=GREEN, thick: int = 3) -> np.ndarray:
    out = bgr(img).copy()
    cv2.polylines(out, [np.asarray(pts, np.int32).reshape(-1, 1, 2)], True, color, thick)
    for i, (x, y) in enumerate(np.asarray(pts, int).reshape(-1, 2)):
        cv2.circle(out, (int(x), int(y)), 7, color, -1)
        cv2.putText(out, str(i), (int(x) + 9, int(y) - 9), cv2.FONT_HERSHEY_SIMPLEX,
                    0.6, color, 2, cv2.LINE_AA)
    return out


def draw_segments(img: np.ndarray, segments, color=GREEN, thick: int = 3) -> np.ndarray:
    out = bgr(img).copy()
    for x1, y1, x2, y2 in np.asarray(segments, int).reshape(-1, 4):
        cv2.line(out, (x1, y1), (x2, y2), color, thick, cv2.LINE_AA)
    return out


def grid(images, cols: int = 2, pad: int = 8, bg: int = 24) -> np.ndarray:
    """Tile images of any size into one panel -- the README figure maker."""
    imgs = [bgr(i) for i in images if i is not None]
    if not imgs:
        return np.zeros((10, 10, 3), np.uint8)
    h = max(i.shape[0] for i in imgs)
    w = max(i.shape[1] for i in imgs)
    rows = (len(imgs) + cols - 1) // cols
    canvas = np.full((rows * h + (rows + 1) * pad, cols * w + (cols + 1) * pad, 3), bg, np.uint8)
    for idx, im in enumerate(imgs):
        r, c = divmod(idx, cols)
        y, x = pad + r * (h + pad), pad + c * (w + pad)
        canvas[y:y + im.shape[0], x:x + im.shape[1]] = im
    return canvas


def heatmap(values: np.ndarray, size=None, alpha_on: np.ndarray | None = None,
            colormap=cv2.COLORMAP_TURBO) -> np.ndarray:
    v = values.astype(np.float32)
    v = (v - v.min()) / max(float(np.ptp(v)), 1e-6)
    hm = cv2.applyColorMap((v * 255).astype(np.uint8), colormap)
    if size is not None:
        hm = cv2.resize(hm, size, interpolation=cv2.INTER_LINEAR)
    if alpha_on is not None:
        hm = cv2.addWeighted(bgr(alpha_on), 0.55, cv2.resize(hm, alpha_on.shape[1::-1]), 0.45, 0)
    return hm


def save_image(img: np.ndarray, path: str) -> str:
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    cv2.imwrite(path, bgr(img))
    return path


def save_gif(frames, path: str, fps: int = 8, max_width: int = 640) -> str:
    """Write a demo GIF. Frames are BGR; imageio wants RGB."""
    import imageio.v2 as imageio

    if not frames:
        return ""
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    out = []
    for f in frames:
        f = bgr(f)
        if f.shape[1] > max_width:
            scale = max_width / f.shape[1]
            f = cv2.resize(f, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
        out.append(cv2.cvtColor(f, cv2.COLOR_BGR2RGB))
    h, w = out[0].shape[:2]
    out = [cv2.resize(f, (w, h)) if f.shape[:2] != (h, w) else f for f in out]
    imageio.mimsave(path, out, duration=1.0 / fps, loop=0)
    return path
