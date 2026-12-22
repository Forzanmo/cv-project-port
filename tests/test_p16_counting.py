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


# ---- the "kalman" path ----------------------------------------------------------------

def test_stacked_pieces_join_but_neighbours_do_not():
    bonnet, boot, neighbour = (100, 50, 80, 30), (102, 95, 78, 40), (190, 50, 80, 90)
    got = sorted(P.stack_fragments([bonnet, boot, neighbour], gap_frac=0.25))
    assert got == [(100, 50, 80, 85), neighbour]
    assert sorted(P.stack_fragments([bonnet, boot], gap_frac=0.0)) == sorted([bonnet, boot])
    assert len(P.stack_fragments([bonnet, (102, 200, 78, 40)], gap_frac=0.25)) == 2      # far behind: another vehicle


def test_a_track_jittering_on_the_line_is_not_counted_and_a_real_crossing_counts_once():
    t = P.KalmanTracker(line_y=100, margin=6)
    seen = []
    for cy in (80, 90, 98, 103, 97, 104, 99, 102):            # hovers on the line
        seen += [t.crossing(i) for i in t.update([(50, cy - 10, 40, 20)]).values()]
    assert seen == [None] * 8
    for cy in (110, 120, 130):
        seen += [t.crossing(i) for i in t.update([(50, cy - 10, 40, 20)]).values()]
    assert [d for d in seen if d] == ["down"]


def test_a_lost_track_is_dropped_instead_of_claiming_a_later_vehicle():
    """The original tracker keeps every track for ever, so a new vehicle could inherit an old, counted one."""
    t = P.KalmanTracker(line_y=100, max_missed=3)
    first = set(t.update([(50, 20, 40, 20)]).values())
    for _ in range(5):
        t.update([])
    assert not t.tracks
    assert set(t.update([(50, 20, 40, 20)]).values()) != first


def test_a_short_occlusion_keeps_the_same_track():
    t = P.KalmanTracker(line_y=1000, max_missed=5)
    ids = []
    for k in range(12):
        boxes = [] if k in (6, 7, 8) else [(50, 20 + 12 * k, 40, 20)]
        ids += list(t.update(boxes).values())
    assert len(set(ids)) == 1


def test_even_exposure_undoes_a_brightness_drop():
    road = np.full((60, 80, 3), 100, np.uint8)
    out = P.even_exposure([road, road, (road * 0.6).astype(np.uint8)])
    assert abs(int(out[2].mean()) - 100) <= 2


def test_kalman_settings_are_the_ones_chosen_on_tuning_seeds_only():
    sel = json.loads((ROOT / "reports" / "P16_TRACKER_SELECTION.json").read_text(encoding="utf-8"))
    assert P.KALMAN_CONFIG == sel["chosen"]
    assert not set(sel["tuning_seeds"]) & set(sel["held_out_seeds"])
    assert not (set(sel["tuning_seeds"]) | set(sel["held_out_seeds"])) & {0, 1, 2, 3, 11, 12, 13, 14}
    best = min(c["total_abs_count_error"] for c in sel["candidates"])
    chosen = next(c for c in sel["candidates"] if all(c[k] == v for k, v in sel["chosen"].items()))
    assert chosen["total_abs_count_error"] == best


def test_a_fragmenting_scene_is_counted_better_than_by_the_original_pipeline():
    from scripts.p16_tracker_select import count
    frames, truth = synth.overhead_traffic_clip(n=120, seed=42)
    H, line = frames[0].shape[0], truth["line_y"]
    old = count(P.detect(frames), H, line, original=True)
    new = count(P.detect_whole(frames, **P.KALMAN_CONFIG), H, line)
    assert abs(new - truth["total"]) < abs(old - truth["total"])


def test_the_original_pipeline_is_still_available_and_unknown_trackers_are_refused():
    m = P.run(tracker="centroid").metrics
    assert m["tracker"] == "centroid" and m["counted_total"] > 0
    with pytest.raises(ValueError, match="tracker"):
        P.run(tracker="sort")
