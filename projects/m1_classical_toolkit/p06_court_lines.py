"""Project 6 -- Sports Court Line Detector & Top-Down Tactical View (Tier 1).

Line segmentation -> Hough -> match to a known court template -> homography ->
top-down view. Stretch done: a clicked player position projected onto the
tactical diagram.

The court quad is found two ways and the better one is used:

  ``hough``  the white line pixels only, with the four court borders recovered as
             the intersections of the extreme Hough lines. Floor colour never
             enters it, so it survives a floor that is not orange.
  ``colour`` the largest convex quad of the colour-segmented playing surface.
             Simpler, but it assumes a warm-coloured floor.

``quad_source`` in the metrics always says which produced the homography.
"""
from __future__ import annotations

import cv2
import numpy as np

from cvkit import classical, geometry, harsh, synth, viz
from cvkit.registry import Param, Result, register

COURT_W, COURT_H = 400, 200      # futsal 40 m x 20 m at 10 px/m


def court_template():
    t = np.full((COURT_H + 40, COURT_W + 40, 3), (48, 78, 150), np.uint8)
    cv2.rectangle(t, (20, 20), (20 + COURT_W, 20 + COURT_H), (245, 245, 245), 2)
    cv2.line(t, (20 + COURT_W // 2, 20), (20 + COURT_W // 2, 20 + COURT_H), (245, 245, 245), 2)
    cv2.circle(t, (20 + COURT_W // 2, 20 + COURT_H // 2), 30, (245, 245, 245), 2)
    return t


def find_court_quad(img):
    """White line pixels -> mask -> largest convex quad of the court surface."""
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
    white = cv2.inRange(hsv, (0, 0, 190), (180, 60, 255))
    blue = cv2.inRange(hsv, (0, 110, 90), (22, 255, 255))       # playing surface (clay/painted floor)
    blue = cv2.morphologyEx(blue, cv2.MORPH_CLOSE, np.ones((15, 15), np.uint8))
    cnts, _ = cv2.findContours(blue, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not cnts:
        return None, white
    c = max(cnts, key=cv2.contourArea)
    peri = cv2.arcLength(c, True)
    approx = cv2.approxPolyDP(c, 0.03 * peri, True)
    if len(approx) != 4:
        hull = cv2.convexHull(c)
        approx = cv2.approxPolyDP(hull, 0.04 * cv2.arcLength(hull, True), True)
    if len(approx) != 4:
        return None, white
    return geometry.order_corners(approx.reshape(4, 2)), white


def quad_from_court_lines(white_mask):
    """Court quad from the white-line mask alone, via Hough-line intersection.

    ``classical.quad_from_hough`` already groups lines into a horizontal and a
    vertical bundle and intersects the extremes, which is exactly the court's
    four touchlines; dilating first joins the dashes a painted line breaks into.
    """
    mask = cv2.dilate(white_mask, np.ones((3, 3), np.uint8), iterations=1)
    quad = classical.quad_from_hough(cv2.Canny(mask, 50, 150))
    return None if quad is None else geometry.order_corners(quad)


def template_line_mask():
    """The court template's own line pixels: borders, centre line, centre circle."""
    m = np.zeros((COURT_H + 40, COURT_W + 40), np.uint8)
    cv2.rectangle(m, (20, 20), (20 + COURT_W, 20 + COURT_H), 255, 2)
    cv2.line(m, (20 + COURT_W // 2, 20), (20 + COURT_W // 2, 20 + COURT_H), 255, 2)
    cv2.circle(m, (20 + COURT_W // 2, 20 + COURT_H // 2), 30, 255, 2)
    return m


def template_score(quad, white_mask) -> float:
    """How well ``quad`` makes the detected lines match the known court template.

    This is the template match the brief asks for, used as a referee rather than
    only as output: warp the white-line mask into template space with the quad's
    homography, then compare how much line lands *on* the template's lines against
    how much lands on bare floor. A quad built from the wrong pair of Hough lines
    scores near zero, so the right arm can be chosen with no ground truth.
    """
    if quad is None:
        return 0.0
    dst = np.float32([[20, 20], [20 + COURT_W, 20], [20 + COURT_W, 20 + COURT_H], [20, 20 + COURT_H]])
    H = cv2.getPerspectiveTransform(geometry.order_corners(quad).astype(np.float32), dst)
    warped = cv2.warpPerspective(white_mask, H, (COURT_W + 40, COURT_H + 40))
    lines = cv2.dilate(template_line_mask(), np.ones((5, 5), np.uint8))
    inside = np.zeros_like(lines)
    cv2.rectangle(inside, (20, 20), (20 + COURT_W, 20 + COURT_H), 255, -1)
    off = cv2.bitwise_and(inside, cv2.bitwise_not(lines))
    on_line = float(np.mean(warped[lines > 0])) / 255.0 if np.any(lines) else 0.0
    on_floor = float(np.mean(warped[off > 0])) / 255.0 if np.any(off) else 0.0
    return round(max(on_line - on_floor, 0.0), 3)


def _plausible(quad, shape, min_area_frac=0.04):
    """Reject a quad that is tiny, inverted or spills far outside the frame."""
    if quad is None:
        return False
    h, w = shape[:2]
    area = cv2.contourArea(quad.astype(np.float32))
    if area < min_area_frac * h * w:
        return False
    pad = 0.25 * max(h, w)
    return bool(np.all(quad[:, 0] > -pad) and np.all(quad[:, 0] < w + pad)
                and np.all(quad[:, 1] > -pad) and np.all(quad[:, 1] < h + pad))


@register(
    id=6, slug="court_lines", title="Sports Court Line Detector & Top-Down View", tier=1,
    milestone="m1_classical_toolkit",
    problem="Detect court lines and warp the view to a top-down tactical diagram.",
    pipeline="line segmentation -> Hough -> court template match -> homography -> top-down warp",
    stretch="Project a clicked player position onto the diagram",
    harsh_aware=True,
    params=[Param("image", "image", "Court photo (omit for synthetic)"),
            Param("corners", "string", "Four court corners 'x,y;x,y;x,y;x,y' (top-left, top-right, bottom-right, bottom-left); skips colour segmentation, needed for real courts"),
            Param("player_x", "number", "Clicked player x (px)"),
            Param("player_y", "number", "Clicked player y (px)"),
            Param("condition", "string", "clean|harsh_sun|night|shadow", default="clean"),
            Param("enhance", "boolean", "Apply the harsh-conditions stage", default=False),
            Param("seed", "integer", "Seed", default=0)],
)
def run(image=None, corners=None, player_x=None, player_y=None, condition="clean", enhance=False, seed=0) -> Result:
    truth_quad, player = None, None
    if image:
        img = cv2.imread(image)
    else:
        img, truth_quad, player = synth.court_photo(seed)
    if player_x is not None and player_y is not None:
        player = (int(player_x), int(player_y))
    img = harsh.degrade(img, condition, seed)
    work = harsh.enhance(img) if enhance else img

    colour_quad, white = find_court_quad(work)
    hough_quad = quad_from_court_lines(white)
    # Score both arms by how well each explains the painted lines, and take the
    # better one. Ties go to Hough, which does not assume a floor colour.
    cands = []
    if _plausible(hough_quad, work.shape):
        cands.append((template_score(hough_quad, white), 1, hough_quad, "hough lines"))
    if _plausible(colour_quad, work.shape):
        cands.append((template_score(colour_quad, white), 0, colour_quad, "colour segmentation"))
    if cands:
        _, _, quad, quad_source = max(cands)
    else:
        quad, quad_source = None, "none"
    if corners:
        quad = geometry.order_corners(np.float32([[float(v) for v in c.split(",")] for c in corners.split(";")]))
        quad_source = "manual corners"
    segs = classical.hough_segments(cv2.Canny(white, 50, 150), 40, 12, 40)
    metrics = {"court_found": quad is not None, "quad_source": quad_source,
               "hough_quad_found": bool(_plausible(hough_quad, work.shape)),
               "colour_quad_found": bool(_plausible(colour_quad, work.shape)),
               "hough_segments": int(len(segs)),
               "template_score_hough": template_score(hough_quad, white),
               "template_score_colour": template_score(colour_quad, white),
               "condition": condition, "enhanced": enhance}
    if quad is None:
        return Result(metrics=metrics, images={"result": work}, summary="Court not found.")

    dst = np.float32([[20, 20], [20 + COURT_W, 20], [20 + COURT_W, 20 + COURT_H], [20, 20 + COURT_H]])
    H = cv2.getPerspectiveTransform(quad, dst)
    top = cv2.warpPerspective(work, H, (COURT_W + 40, COURT_H + 40))
    tactical = court_template()
    if truth_quad is not None:
        truth = geometry.order_corners(truth_quad)

        def corner_err(q):
            if not _plausible(q, work.shape):
                return None
            return round(float(np.mean(np.linalg.norm(geometry.order_corners(q) - truth, axis=1))), 2)

        metrics["corner_error_px"] = corner_err(quad)
        # Both arms are measured on every synthetic scene, so the README can say
        # which method is actually more accurate instead of guessing.
        metrics["corner_error_px_hough"] = corner_err(hough_quad)
        metrics["corner_error_px_colour"] = corner_err(colour_quad)
    if player is not None:
        p = cv2.perspectiveTransform(np.float32([[player]]), H)[0, 0]
        cv2.circle(tactical, (int(p[0]), int(p[1])), 8, viz.YELLOW, -1)
        metrics["player_xy_m"] = [round(float(p[0] - 20) / 10, 1), round(float(p[1] - 20) / 10, 1)]
    detected = viz.draw_segments(viz.draw_quad(work, quad), segs, viz.YELLOW, 2)
    if player is not None:
        cv2.circle(detected, tuple(map(int, player)), 9, viz.RED, 3)
    return Result(metrics=metrics, images={"input": img, "detected": detected, "top_down": top,
                                           "tactical": tactical,
                                           "panel": viz.grid([detected, top, tactical], cols=3)},
                  frames=[img, detected, top, tactical],
                  summary=f"Court found via {quad_source}; warped to top-down."
                          + (f" Player at {metrics['player_xy_m']} m." if player is not None else ""))
