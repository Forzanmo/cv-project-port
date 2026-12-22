"""Tools the owner uses for real captures. Generated inputs: these test code, they are not evidence."""
import subprocess
import sys
from pathlib import Path

import cv2
import numpy as np

from cvkit import geometry
from scripts import captures, make_print_pack

ROOT = Path(__file__).resolve().parent.parent


def test_a_calibration_is_used_only_at_the_pixel_size_it_was_made_at(tmp_path, monkeypatch):
    monkeypatch.setattr(captures, "CAPTURES", tmp_path)
    np.savez(tmp_path / "calibration_photo.npz", K=np.eye(3), dist=np.zeros(5), rms=0.3, size=np.array((400, 300)))
    cv2.imwrite(str(tmp_path / "same.jpg"), np.zeros((300, 400, 3), np.uint8))
    cv2.imwrite(str(tmp_path / "turned.jpg"), np.zeros((400, 300, 3), np.uint8))
    assert captures._calibration_for(tmp_path / "same.jpg") == str(tmp_path / "calibration_photo.npz")
    assert captures._calibration_for(tmp_path / "turned.jpg") is None


def test_the_printed_board_calibrates_and_the_markers_are_read():
    board = make_print_pack.checkerboard()
    ok, corners = cv2.findChessboardCorners(cv2.resize(board, None, fx=0.3, fy=0.3), (9, 6))
    assert ok and len(corners) == 54
    detector = cv2.aruco.ArucoDetector(cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_4X4_50))
    for i, page in enumerate(make_print_pack.markers()):
        found, ids, _ = detector.detectMarkers(page)
        assert ids.ravel().tolist() == [i]
        side_mm = np.linalg.norm(found[0][0][0] - found[0][0][1]) / make_print_pack.DPI * 25.4
        assert abs(side_mm - 60) < 0.5


def test_calibration_script_records_the_photo_size(tmp_path):
    board = cv2.cvtColor(cv2.resize(make_print_pack.checkerboard(), (877, 620)), cv2.COLOR_GRAY2BGR)
    for k, (dx, dy) in enumerate(((0, 40), (50, 10), (90, 70), (30, 100))):
        src = np.float32([[0, 0], [877, 0], [877, 620], [0, 620]])
        dst = np.float32([[60 + dx, 60], [900, 60 + dy], [900 - dy, 640], [60, 660 - dx]])
        cv2.imwrite(str(tmp_path / f"{k}.jpg"),
                    cv2.warpPerspective(board, cv2.getPerspectiveTransform(src, dst), (960, 720), borderValue=(255,) * 3))
    out = tmp_path / "calibration.npz"
    r = subprocess.run([sys.executable, str(ROOT / "scripts/calibrate_camera.py"), str(tmp_path), "--out", str(out)],
                       capture_output=True, text=True)
    assert r.returncode == 0, r.stdout + r.stderr
    assert np.load(out)["size"].tolist() == [960, 720]
    assert geometry.load_calibration(out)[0].shape == (3, 3)
