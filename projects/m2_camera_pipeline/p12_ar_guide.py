"""Project 12 -- AR Museum & Campus Exhibit Guide (Tier 2).

Calibration -> ArUco detection -> solvePnP pose -> anchored overlay. Stretch
done: several distinct markers, each triggering different overlay content.
"""
from __future__ import annotations

import cv2
import numpy as np

from cvkit import geometry, harsh, synth, viz
from cvkit.registry import Param, Result, register

CONTENT = {
    0: ("Pyramids of Giza", "Built c. 2560 BC for Khufu"),
    1: ("MSA Campus - Library", "Open 8:00-22:00, Block C"),
    2: ("Khan el-Khalili", "Cairo's historic bazaar"),
}


def detect(img):
    dic = cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_4X4_50)
    det = cv2.aruco.ArucoDetector(dic, cv2.aruco.DetectorParameters())
    corners, ids, _ = det.detectMarkers(img)
    return corners, (ids.ravel() if ids is not None else np.array([]))


def overlay(frame, corners, mid, rvec, tvec, K, marker_mm):
    h = marker_mm
    box = np.float32([[0, 0, 0], [h, 0, 0], [h, h, 0], [0, h, 0],
                      [0, 0, -h], [h, 0, -h], [h, h, -h], [0, h, -h]]) - np.float32([h / 2, h / 2, 0])
    p = geometry.project_points(box, rvec, tvec, K).astype(int)
    for i in range(4):
        cv2.line(frame, tuple(p[i]), tuple(p[(i + 1) % 4]), viz.GREEN, 3)
        cv2.line(frame, tuple(p[i + 4]), tuple(p[4 + (i + 1) % 4]), viz.GREEN, 3)
        cv2.line(frame, tuple(p[i]), tuple(p[i + 4]), viz.GREEN, 3)
    title, body = CONTENT.get(int(mid), (f"Marker {mid}", "No content"))
    x, y = int(corners[:, 0].min()), int(corners[:, 1].min()) - 70
    cv2.rectangle(frame, (x - 6, y - 26), (x + 330, y + 30), (20, 20, 24), -1)
    cv2.putText(frame, title, (x, y), cv2.FONT_HERSHEY_SIMPLEX, 0.65, viz.YELLOW, 2, cv2.LINE_AA)
    cv2.putText(frame, body, (x, y + 22), cv2.FONT_HERSHEY_SIMPLEX, 0.5, viz.WHITE, 1, cv2.LINE_AA)


@register(
    id=12, slug="ar_guide", title="AR Museum & Campus Exhibit Guide", tier=2,
    milestone="m2_camera_pipeline",
    problem="Detect a printed marker and overlay anchored information.",
    pipeline="calibration -> ArUco detect -> solvePnP pose -> anchored overlay",
    stretch="Multiple markers each triggering different content",
    harsh_aware=True,
    params=[Param("video", "string", "Clip of printed ArUco 4x4 markers (omit for synthetic)"),
            Param("calibration", "string", "Path to calibration.npz from scripts/calibrate_camera.py (else assumed intrinsics)"),
            Param("n_markers", "integer", "Synthetic markers in scene", default=2),
            Param("marker_mm", "number", "Printed marker side in mm", default=60.0),
            Param("condition", "string", "clean|harsh_sun|night|shadow", default="clean"),
            Param("enhance", "boolean", "Apply the harsh-conditions stage", default=False),
            Param("seed", "integer", "Seed", default=0)],
)
def run(video=None, calibration=None, n_markers=2, marker_mm=60.0, condition="clean", enhance=False, seed=0) -> Result:
    if video:
        cap, frames = cv2.VideoCapture(video), []
        while len(frames) < 120:
            ok, f = cap.read()
            if not ok:
                break
            frames.append(f)
        cap.release()
        if not frames:
            raise FileNotFoundError(video)
        ids_truth = []
    else:
        frames, ids_truth, _ = synth.aruco_scene(n_markers, seed, marker_mm=marker_mm)
    dist = None
    if calibration:
        cal = np.load(calibration, allow_pickle=False)
        K, dist = cal["K"], cal["dist"]
    else:
        K = geometry.default_intrinsics(frames[0].shape)
    half = marker_mm / 2.0
    obj = np.float32([[-half, half, 0], [half, half, 0], [half, -half, 0], [-half, -half, 0]])
    out, found, expected, dists = [], 0, 0, []
    for i, f in enumerate(frames):
        f = harsh.degrade(f, condition, seed + i)
        work = harsh.enhance(f, "light") if enhance else f
        corners, ids = detect(work)
        vis = work.copy()
        expected += len(ids_truth)
        for c, mid in zip(corners, ids):
            found += 1
            rvec, tvec, ok = geometry.pose_from_planar_points(obj, c.reshape(4, 2), K, dist)
            if ok:
                dists.append(float(np.linalg.norm(tvec)))
                overlay(vis, c.reshape(4, 2), mid, rvec, tvec, K, marker_mm)
        out.append(vis)
    metrics = {"markers_in_scene": len(ids_truth), "markers_detected_total": found,
               "calibrated": bool(calibration),
               "detection_rate_pct": round(100 * found / max(expected, 1), 1) if ids_truth else None,
               "distinct_content_triggered": len(set(ids_truth) & set(CONTENT)),
               "mean_distance_mm": round(float(np.mean(dists)), 1) if dists else None,
               "condition": condition, "enhanced": enhance}
    return Result(metrics=metrics, images={"result": out[len(out) // 2]}, frames=out,
                  summary=(f"Detected {metrics['detection_rate_pct']}% of markers; pose recovered with solvePnP." if ids_truth
                           else f"{found} marker detections across {len(frames)} frames; pose via solvePnP."))
