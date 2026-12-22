"""Make the A4 sheets the captures need: checkerboard and AR markers.

    python scripts/make_print_pack.py      # writes outputs/print_pack.pdf

Print at 100% ("actual size"), then measure one checkerboard square and one marker with a
ruler: 25 mm and 60 mm. If they differ, use the measured size. The bubble sheet is separate:
``python scripts/make_bubble_sheet.py``.
"""
import sys
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parent.parent
DPI = 300
A4 = (3508, 2480)                       # portrait, height x width in pixels
SQUARE_MM, MARKER_MM = 25, 60


def px(mm):
    return int(round(mm / 25.4 * DPI))


def checkerboard(cols=10, rows=7):
    """Landscape sheet with cols x rows squares, so 9 x 6 inner corners."""
    s = px(SQUARE_MM)
    page = np.full((A4[1], A4[0]), 255, np.uint8)
    y0, x0 = (A4[1] - rows * s) // 2, (A4[0] - cols * s) // 2
    for r in range(rows):
        for c in range(cols):
            if (r + c) % 2 == 0:
                page[y0 + r * s:y0 + (r + 1) * s, x0 + c * s:x0 + (c + 1) * s] = 0
    return page


def markers(ids=(0, 1, 2)):
    """One portrait sheet per 60 mm DICT_4X4_50 marker."""
    d = cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_4X4_50)
    side, pages = px(MARKER_MM), []
    for i in ids:
        page = np.full(A4, 255, np.uint8)
        y0, x0 = (A4[0] - side) // 2, (A4[1] - side) // 2
        page[y0:y0 + side, x0:x0 + side] = cv2.aruco.generateImageMarker(d, i, side)
        cv2.putText(page, f"Marker {i}: black square is {MARKER_MM} mm", (x0 - 150, y0 + side + 250),
                    cv2.FONT_HERSHEY_SIMPLEX, 2.0, 0, 4, cv2.LINE_AA)
        pages.append(page)
    return pages


def main():
    out = Path(sys.argv[1]) if len(sys.argv) > 1 else ROOT / "outputs" / "print_pack.pdf"
    out.parent.mkdir(parents=True, exist_ok=True)
    pages = [Image.fromarray(p) for p in [checkerboard(), *markers()]]
    pages[0].save(out, save_all=True, append_images=pages[1:], resolution=DPI)
    print(f"wrote {out}: {len(pages)} pages; print at 100%")


if __name__ == "__main__":
    main()
