"""Project 16's counter: both directions, fragment merging, HD input."""
import json
from pathlib import Path

import cv2
import numpy as np
import pytest

from cvkit import synth
from projects.m4_motion_segmentation import p16_vehicle_counter as P

ROOT = Path(__file__).resolve().parent.parent


def _write(path, frames, fps=10):
    h, w = frames[0].shape[:2]
    vw = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"MJPG"), fps, (w, h))
    for f in frames:
        vw.write(f)
    vw.release()
    return path


@pytest.mark.parametrize("prev,cur,want", [(100, 130, "down"), (130, 100, "up"), (100, 110, None),
                                           (130, 140, None), (119, 120, "down"), (120, 119, "up")])
def test_crossing_direction(prev, cur, want):
    assert P.crossing_direction(prev, cur, 120) == want


def test_vehicles_moving_up_the_frame_are_counted(tmp_path):
    """Breaks if only top-to-bottom crossings count: a clip flipped upside down then counts nothing."""
    frames, truth = synth.traffic_clip(60, seed=0)
    flipped = [f[::-1].copy() for f in frames]
    path = _write(tmp_path / "up.avi", flipped)
    line_frac = 1 - truth["line_y"] / frames[0].shape[0]
    m = P.run(video=str(path), line_y_frac=line_frac).metrics
    assert m["counted_up"] > 0 and m["counted_down"] == 0
    assert m["counted_total"] == m["counted_up"]


def test_merge_fragments_joins_boxes_within_the_gap_and_keeps_far_ones_apart():
    a, b, c = (10, 10, 20, 20), (35, 12, 20, 20), (200, 200, 20, 20)     # a-b gap 5 px; c far away
    assert sorted(P.merge_fragments([a, b, c], gap=8)) == [(10, 10, 45, 22), c]
    assert sorted(P.merge_fragments([a, b, c], gap=3)) == sorted([a, b, c])


def test_merge_fragments_chains_and_zero_gap_changes_nothing():
    boxes = [(0, 0, 10, 10), (14, 0, 10, 10), (28, 0, 10, 10)]          # 4 px gaps, a chain
    assert P.merge_fragments(boxes, gap=5) == [(0, 0, 38, 10)]
    assert sorted(P.merge_fragments(boxes, gap=0)) == sorted(boxes)


def test_hd_frames_are_downscaled_to_the_working_width(tmp_path):
    big = [np.full((1080, 1920, 3), 100, np.uint8) for _ in range(3)]
    frames, _ = P.read_video(_write(tmp_path / "hd.avi", big))
    assert frames[0].shape[1] == P.WORK_WIDTH and frames[0].shape[0] == round(1080 * P.WORK_WIDTH / 1920)
    small = [np.full((432, 768, 3), 100, np.uint8) for _ in range(3)]
    frames, _ = P.read_video(_write(tmp_path / "sd.avi", small))
    assert frames[0].shape[:2] == (432, 768)                          # never upscaled


def test_calibration_follows_the_downscale(tmp_path):
    """A K calibrated on the full 1920 px frame must be scaled with the frames: the
    focal length in the reported scale source is the working-width one, and the
    ground scale (metres per pixel) grows by the same factor."""
    big = [np.full((1080, 1920, 3), 100, np.uint8) for _ in range(3)]
    clip = _write(tmp_path / "hd.avi", big)
    K = np.array([[1500.0, 0, 960], [0, 1500.0, 540], [0, 0, 1]])
    cal = tmp_path / "calibration.npz"
    np.savez(cal, K=K, dist=np.zeros(5), rms=0.3)
    m = P.run(video=str(clip), calibration=str(cal), max_frames=3).metrics
    s = P.WORK_WIDTH / 1920
    assert f"f={1500 * s:.0f} px" in m["scale_source"]


def test_scale_intrinsics_scales_focal_and_centre_only():
    K = np.array([[1000.0, 0, 960], [0, 1000.0, 540], [0, 0, 1]])
    out = P.scale_intrinsics(K, 0.5)
    assert np.allclose(out, [[500, 0, 480], [0, 500, 270], [0, 0, 1]])
    assert K[0, 0] == 1000.0                                             # input untouched


def test_merge_gap_is_the_one_chosen_on_tuning_seeds_only():
    """The gap must come from the committed selection, made on seeds that are neither
    scored (0-3) nor used to train the classifier (11-14)."""
    sel = json.loads((ROOT / "reports" / "P16_MERGE_SELECTION.json").read_text(encoding="utf-8"))
    assert P.MERGE_GAP_PX == sel["chosen_gap_px"]
    assert not set(sel["tuning_seeds"]) & {0, 1, 2, 3, 11, 12, 13, 14}
    best = min(sel["candidates"], key=lambda c: (c["total_abs_count_error"], c["gap_px"]))
    assert best["gap_px"] == sel["chosen_gap_px"]
