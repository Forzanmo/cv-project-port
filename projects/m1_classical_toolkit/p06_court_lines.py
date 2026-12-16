"""Project 6 -- Sports Court Line Detector & Top-Down Tactical View (Tier 1).

Line segmentation -> Hough -> match to a known court template -> homography ->
top-down view. Stretch done: a clicked player position projected onto the
tactical diagram.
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

    quad, white = find_court_quad(work)
    if corners:
        quad = geometry.order_corners(np.float32([[float(v) for v in c.split(",")] for c in corners.split(";")]))
    segs = classical.hough_segments(cv2.Canny(white, 50, 150), 40, 12, 40)
    metrics = {"court_found": quad is not None, "hough_segments": int(len(segs)),
               "condition": condition, "enhanced": enhance}
    if quad is None:
        return Result(metrics=metrics, images={"result": work}, summary="Court not found.")

    dst = np.float32([[20, 20], [20 + COURT_W, 20], [20 + COURT_W, 20 + COURT_H], [20, 20 + COURT_H]])
    H = cv2.getPerspectiveTransform(quad, dst)
    top = cv2.warpPerspective(work, H, (COURT_W + 40, COURT_H + 40))
    tactical = court_template()
    if truth_quad is not None:
        metrics["corner_error_px"] = round(float(np.mean(np.linalg.norm(
            geometry.order_corners(quad) - geometry.order_corners(truth_quad), axis=1))), 2)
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
                  summary="Court found; warped to top-down."
                          + (f" Player at {metrics['player_xy_m']} m." if player is not None else ""))
