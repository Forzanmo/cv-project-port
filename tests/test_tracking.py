"""The comparison tracker for project 16 (cvkit/tracking.py)."""
import json
from pathlib import Path

import cv2
import numpy as np
import pytest

from cvkit import synth
from cvkit import tracking as T
from projects.m4_motion_segmentation import p16_vehicle_counter as P

ROOT = Path(__file__).resolve().parent.parent


def test_stacked_pieces_join_but_neighbours_do_not():
    bonnet, boot, neighbour = (100, 50, 80, 30), (102, 95, 78, 40), (190, 50, 80, 90)
    got = sorted(T.stack_fragments([bonnet, boot, neighbour], gap_frac=0.25))
    assert got == [(100, 50, 80, 85), neighbour]
    assert sorted(T.stack_fragments([bonnet, boot], gap_frac=0.0)) == sorted([bonnet, boot])
    assert len(T.stack_fragments([bonnet, (102, 200, 78, 40)], gap_frac=0.25)) == 2      # far behind: another vehicle


def test_a_track_jittering_on_the_line_is_not_counted_and_a_real_crossing_counts_once():
    t = T.KalmanTracker(line_y=100, margin=6)
    seen = []
    for cy in (80, 90, 98, 103, 97, 104, 99, 102):            # hovers on the line
        seen += [t.crossing(i) for i in t.update([(50, cy - 10, 40, 20)]).values()]
    assert seen == [None] * 8
    for cy in (110, 120, 130):
        seen += [t.crossing(i) for i in t.update([(50, cy - 10, 40, 20)]).values()]
    assert [d for d in seen if d] == ["down"]


def test_a_lost_track_is_dropped_instead_of_claiming_a_later_vehicle():
    """The original tracker keeps every track for ever, so a new vehicle could inherit an old, counted one."""
    t = T.KalmanTracker(line_y=100, max_missed=3)
    first = set(t.update([(50, 20, 40, 20)]).values())
    for _ in range(5):
        t.update([])
    assert not t.tracks
    assert set(t.update([(50, 20, 40, 20)]).values()) != first


def test_a_short_occlusion_keeps_the_same_track():
    t = T.KalmanTracker(line_y=1000, max_missed=5)
    ids = []
    for k in range(12):
        boxes = [] if k in (6, 7, 8) else [(50, 20 + 12 * k, 40, 20)]
        ids += list(t.update(boxes).values())
    assert len(set(ids)) == 1


def test_even_exposure_undoes_a_brightness_drop():
    road = np.full((60, 80, 3), 100, np.uint8)
    out = T.even_exposure([road, road, (road * 0.6).astype(np.uint8)])
    assert abs(int(out[2].mean()) - 100) <= 2


def test_kalman_settings_are_the_ones_chosen_on_tuning_seeds_only():
    sel = json.loads((ROOT / "reports" / "P16_TRACKER_SELECTION.json").read_text(encoding="utf-8"))
    assert T.KALMAN_CONFIG == sel["chosen"]
    assert not set(sel["tuning_seeds"]) & set(sel["held_out_seeds"])
    assert not (set(sel["tuning_seeds"]) | set(sel["held_out_seeds"])) & {0, 1, 2, 3, 11, 12, 13, 14}
    best = min(c["total_abs_count_error"] for c in sel["candidates"])
    chosen = next(c for c in sel["candidates"] if all(c[k] == v for k, v in sel["chosen"].items()))
    assert chosen["total_abs_count_error"] == best


def test_a_fragmenting_scene_is_counted_better_than_by_the_original_pipeline():
    from scripts.p16_tracker_select import count_original
    frames, truth = synth.overhead_traffic_clip(n=120, seed=42)
    H, line = frames[0].shape[0], truth["line_y"]
    old = count_original(P.detect(frames), H, line)
    new = sum(T.count_crossings(T.detect_whole(frames, **T.KALMAN_CONFIG), H, line).values())
    assert abs(new - truth["total"]) < abs(old - truth["total"])


def test_count_video_reads_a_clip_and_reports_both_directions(tmp_path):
    vw = cv2.VideoWriter(str(tmp_path / "c.avi"), cv2.VideoWriter_fourcc(*"MJPG"), 10, (300, 240))
    for k in range(50):
        f = np.full((240, 300, 3), 90, np.uint8)
        y = 6 * k - 70
        cv2.rectangle(f, (120, y), (160, y + 60), (30, 60, 220), -1)
        vw.write(f)
    vw.release()
    m = T.count_video(tmp_path / "c.avi", line_y_frac=0.5)
    assert (m["counted_down"], m["counted_up"], m["frames_read"]) == (1, 0, 50)
    with pytest.raises(FileNotFoundError):
        T.count_video(tmp_path / "missing.mp4")


def test_the_tracker_choice_follows_vehicle_shape_and_its_recorded_threshold():
    rec = json.loads((ROOT / "reports" / "P16_SCENE_SELECTION.json").read_text(encoding="utf-8"))
    assert T.ELONGATION_THRESHOLD == rec["threshold"]
    assert not set(rec["tuning_seeds"]) & set(rec["held_out_seeds"])
    tall, wide = [[(10, 50, 20, 60)]] * 5, [[(10, 50, 60, 20)]] * 5
    assert T.choose_tracker(T.elongation(tall, 400)) == "kalman"
    assert T.choose_tracker(T.elongation(wide, 400)) == "centroid"
    assert T.choose_tracker(T.elongation([[], []], 400)) == "centroid"         # nothing moved
    assert T.elongation([[(10, 0, 20, 60)]], 400) is None                      # still entering the view


def test_auto_reports_the_count_of_the_tracker_it_names():
    frames, truth = synth.traffic_clip(60, seed=61)
    auto = T.count_frames(frames, truth["line_y"])
    assert auto == {**T.count_frames(frames, truth["line_y"], auto["tracker"]), "elongation": auto["elongation"]}
    with pytest.raises(ValueError):
        T.count_frames(frames, truth["line_y"], "best")
