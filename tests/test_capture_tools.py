"""Tools the owner uses for real captures. Generated inputs: these test code, they are not evidence."""
import json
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
    r = subprocess.run([sys.executable, str(ROOT / "scripts/calibrate_camera.py"), str(tmp_path), "--out", str(out.with_suffix(""))],
                       capture_output=True, text=True)
    assert r.returncode == 0, r.stdout + r.stderr
    assert str(out) in r.stdout                       # the reported name is the file written
    assert np.load(out)["size"].tolist() == [960, 720]
    assert geometry.load_calibration(out)[0].shape == (3, 3)


def test_an_unreadable_calibration_is_recorded_and_does_not_stop_the_run(tmp_path, monkeypatch):
    folder = tmp_path / "p08_measure"
    folder.mkdir()
    cv2.imwrite(str(folder / "a.jpg"), np.zeros((30, 40, 3), np.uint8))
    cv2.imwrite(str(folder / "b.jpg"), np.zeros((30, 40, 3), np.uint8))
    (tmp_path / "calibration_bad.npz").write_bytes(b"not a zip")
    monkeypatch.setattr(captures, "CAPTURES", tmp_path)
    monkeypatch.setattr(captures, "REPORTS", tmp_path)
    monkeypatch.setattr(captures, "CAPTURE_SPEC", [("p08_measure", 8, "image", 1, "")])
    captures.run()
    rows = json.loads((tmp_path / "captured_results.json").read_text())["rows"]
    assert [r["ok"] for r in rows] == [False, False]


def test_every_download_in_the_evidence_workflow_is_pinned_and_checked():
    text = (ROOT / ".github/workflows/closure-evidence.yml").read_text(encoding="utf-8")
    assert "/raw/master/" not in text
    assert text.index("/tmp/ahcd.zip\" | sha256sum -c -") < text.index("unzip -q -o /tmp/ahcd.zip")


def _clip(path, n, size=(160, 120)):
    w = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), 30, size)
    for i in range(n):
        w.write(np.full((size[1], size[0], 3), i % 250, np.uint8))
    w.release()


def test_parking_samples_a_long_clip_without_holding_every_frame(tmp_path):
    from projects.m2_camera_pipeline.p07_parking import sample_clip
    _clip(tmp_path / "c.avi", 130)
    cap, every = cv2.VideoCapture(str(tmp_path / "c.avi")), []
    while (got := cap.read())[0]:
        every.append(got[1])
    want = every[::len(every) // 40][:40]
    got = sample_clip(str(tmp_path / "c.avi"), 40)
    assert len(got) == 40 and all(np.array_equal(a, b) for a, b in zip(got, want))


def test_captured_clips_are_scored_whole_or_not_at_all(tmp_path, monkeypatch):
    for name in ("p02_lane_detector", "p16_vehicle_counter"):
        (tmp_path / name).mkdir()
    _clip(tmp_path / "p02_lane_detector/day.mp4", 40)
    _clip(tmp_path / "p16_vehicle_counter/long.mp4", 620)
    (tmp_path / "p16_vehicle_counter/truth.csv").write_text("file,true_count\nlong.mp4,9\n")
    monkeypatch.setattr(captures, "CAPTURES", tmp_path)
    monkeypatch.setattr(captures, "REPORTS", tmp_path)
    monkeypatch.setattr(captures, "CAPTURE_SPEC", [("p02_lane_detector", 2, "video", 1, ""),
                                                   ("p16_vehicle_counter", 16, "video", 1, "")])
    captures.run()
    lane, count = json.loads((tmp_path / "captured_results.json").read_text())["rows"]
    assert lane["ok"] and lane["metrics"]["frames"] == 40
    assert count["ok"] and "not scored" in count["summary"] and "abs_error_vs_true_count" not in count
