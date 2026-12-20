"""Public footage the briefs allow (P2 dashcam, P16 traffic camera): how it is measured.

There is no ground truth for the dashcam clips, so P2 reports only how often a lane
was found and how steady the lane centre is, never an accuracy.
"""
import cv2
import numpy as np
import pytest

from cvkit import synth
from projects.m1_classical_toolkit import p02_lane_detector as P2


def _write_clip(path, frames, fps=25):
    h, w = frames[0].shape[:2]
    vw = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"MJPG"), fps, (w, h))
    for f in frames:
        vw.write(f)
    vw.release()
    return path


@pytest.fixture
def road_clip(tmp_path):
    frames, _ = synth.road_frames(40, seed=0)
    return _write_clip(tmp_path / "road.avi", frames), frames


def test_measure_video_reads_every_frame_not_just_the_default_24(road_clip):
    path, frames = road_clip
    m = P2.measure_video(path)
    assert m["frames"] == len(frames) == 40


def test_measure_video_can_stop_early(road_clip):
    path, _ = road_clip
    assert P2.measure_video(path, max_frames=10)["frames"] == 10


def test_found_rate_counts_only_frames_where_this_frame_found_both_lines(tmp_path):
    """Breaks if the found rate is read from the smoothed tracker: it keeps the last
    lane through blank frames, so 'shown' stays high while nothing was found."""
    frames, _ = synth.road_frames(20, seed=0)
    blank = [np.full_like(frames[0], 90) for _ in range(20)]
    path = _write_clip(tmp_path / "gap.avi", frames + blank)
    m = P2.measure_video(path)
    assert m["lane_found_pct"] <= 50.0          # the 20 blank frames find nothing
    assert m["lane_shown_pct"] > m["lane_found_pct"]   # the tracker carries the lane through them


def test_centre_stability_is_reported_and_nothing_is_called_accuracy(road_clip):
    path, _ = road_clip
    m = P2.measure_video(path)
    for k in ("centre_jitter_px_median", "centre_jitter_px_p95", "centre_offset_px_std"):
        assert isinstance(m[k], float) and m[k] >= 0
    assert m["ground_truth"] == "none: lane-found rate and centre stability only, not accuracy"
    assert not [k for k in m if "accuracy" in k or "error" in k]


def test_a_steady_road_has_less_centre_jitter_than_a_shaking_one(tmp_path):
    # One still frame repeated is a perfectly steady camera; the same frame shifted
    # left and right in turn is a shaking one. (The synthetic road's own lane moves
    # from frame to frame, so it cannot serve as the steady case.)
    frame = synth.road_frames(1, seed=0)[0][0]
    steady = _write_clip(tmp_path / "steady.avi", [frame] * 30)
    shaky = _write_clip(tmp_path / "shaky.avi", [np.roll(frame, 30 if i % 2 else -30, axis=1) for i in range(30)])
    calm, shaken = P2.measure_video(steady), P2.measure_video(shaky)
    assert calm["lane_found_pct"] > 90 and shaken["lane_found_pct"] > 90
    assert calm["centre_jitter_px_median"] < 1.0 < shaken["centre_jitter_px_median"]


def test_measure_video_refuses_a_missing_file(tmp_path):
    with pytest.raises(FileNotFoundError):
        P2.measure_video(tmp_path / "missing.mp4")


# --- scripts/public_footage.py: the report ---

def _script():
    import importlib.util
    from pathlib import Path
    path = Path(__file__).resolve().parent.parent / "scripts" / "public_footage.py"
    spec = importlib.util.spec_from_file_location("public_footage", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_report_labels_footage_as_public_and_records_its_hash(tmp_path, road_clip, monkeypatch):
    S = _script()
    path, _ = road_clip
    folder = tmp_path / "captures" / "p02_lane_detector"
    folder.mkdir(parents=True)
    (folder / "project_video.mp4").write_bytes(path.read_bytes())
    monkeypatch.setattr(S, "CAPTURES", tmp_path / "captures")
    monkeypatch.setattr(S, "REPORTS", tmp_path)
    out = S.main()
    row = next(r for r in out["rows"] if r["file"] == "project_video.mp4")
    assert row["provenance"] == "public footage (not self-captured)"
    assert row["sha256"] == S.sha256(folder / "project_video.mp4")
    assert row["metrics"]["frames"] == 40
    md = (tmp_path / "PUBLIC_FOOTAGE_RESULTS.md").read_text(encoding="utf-8")
    assert "public footage (not self-captured)" in md
    assert "accuracy" not in md.replace("not accuracy", "")
    assert "No night clip" in md
    assert "not that they are the right lines" in md


def test_report_lists_a_registered_clip_that_is_missing(tmp_path, monkeypatch):
    S = _script()
    monkeypatch.setattr(S, "CAPTURES", tmp_path / "captures")
    monkeypatch.setattr(S, "REPORTS", tmp_path)
    out = S.main()
    assert {"p02_lane_detector/challenge_video.mp4", "p02_lane_detector/project_video.mp4"} <= set(out["missing"])
    assert not out["rows"]


def _p16_folder(tmp_path, monkeypatch, S, truth=None):
    folder = tmp_path / "captures" / "p16_vehicle_counter"
    folder.mkdir(parents=True)
    (folder / "car-detection.mp4").write_bytes(b"stand-in clip")
    if truth is not None:
        (folder / "truth.csv").write_text(truth, encoding="utf-8")
    monkeypatch.setattr(S, "CAPTURES", tmp_path / "captures")
    monkeypatch.setattr(S, "REPORTS", tmp_path)
    real = S.measure
    monkeypatch.setattr(S, "measure", lambda pid, path: (
        {"counted_total": 6, "counted_by_class": {"car": 4, "bus": 0, "truck": 2, "motorcycle": 0},
         "frames_read": 377, "line_y": 267, "classifier_trained_on": "synthetic junction detections"}
        if pid == 16 else real(pid, path)))
    return folder


def test_p16_count_is_scored_against_the_hand_count(tmp_path, monkeypatch):
    S = _script()
    _p16_folder(tmp_path, monkeypatch, S, truth="file,true_count\ncar-detection.mp4,4\n")
    row = next(r for r in S.main()["rows"] if r["project"] == 16)
    assert row["true_count"] == 4 and row["count_error"] == 2 and row["abs_count_error"] == 2
    assert row["count_error_pct"] == 50.0
    md = (tmp_path / "PUBLIC_FOOTAGE_RESULTS.md").read_text(encoding="utf-8")
    assert "public car-park aisle clip, not a road or junction, 4 vehicles, cars only" in md
    assert "6 counted vs 4 true (+50%)" in md
    assert "trained on synthetic" in md
    assert "in both directions" in md and "only downward" not in md
    # a class tally from a classifier trained on synthetic crops is not a class accuracy
    assert "class accuracy" not in md.replace("no class accuracy", "")
    assert "km/h" not in md


def test_p16_without_a_hand_count_is_not_scored(tmp_path, monkeypatch):
    S = _script()
    _p16_folder(tmp_path, monkeypatch, S)
    row = next(r for r in S.main()["rows"] if r["project"] == 16)
    assert row["true_count"] is None and row["count_error"] is None and row["count_error_pct"] is None


def test_a_truth_csv_saved_with_a_bom_is_still_read(tmp_path, monkeypatch):
    """Excel and PowerShell 5.1 write a BOM; the count must not silently go unscored."""
    S = _script()
    folder = _p16_folder(tmp_path, monkeypatch, S)
    (folder / "truth.csv").write_bytes("file,true_count\ncar-detection.mp4,4\n".encode("utf-8-sig"))
    row = next(r for r in S.main()["rows"] if r["project"] == 16)
    assert row["true_count"] == 4


def test_an_unreadable_clip_is_reported_and_the_others_still_run(tmp_path, road_clip, monkeypatch):
    S = _script()
    path, _ = road_clip
    folder = tmp_path / "captures" / "p02_lane_detector"
    folder.mkdir(parents=True)
    (folder / "project_video.mp4").write_bytes(path.read_bytes())
    (folder / "challenge_video.mp4").write_bytes(b"not a video")
    monkeypatch.setattr(S, "CAPTURES", tmp_path / "captures")
    monkeypatch.setattr(S, "REPORTS", tmp_path)
    out = S.main()
    good = next(r for r in out["rows"] if r["file"] == "project_video.mp4")
    bad = next(r for r in out["rows"] if r["file"] == "challenge_video.mp4")
    assert good["metrics"]["frames"] == 40
    assert bad["metrics"] is None and bad["error"]
    md = (tmp_path / "PUBLIC_FOOTAGE_RESULTS.md").read_text(encoding="utf-8")
    assert "could not be measured" in md and "challenge_video.mp4" in md


def test_p16_reads_the_whole_clip_however_long(tmp_path, monkeypatch):
    """The hand count covers the whole clip, so the counter must not stop at its 600-frame default."""
    S = _script()
    from projects.m4_motion_segmentation import p16_vehicle_counter as P16
    frames, _ = synth.road_frames(3, seed=0)
    clip = _write_clip(tmp_path / "c.avi", frames * 250)           # 750 frames
    seen = {}

    class _R:
        metrics = {"counted_total": 3, "frames_read": 750, "counted_down": 2, "counted_up": 1, "merge_gap_px": 0}

    monkeypatch.setattr(P16, "run", lambda **kw: seen.update(kw) or _R())
    m = S.measure(16, clip)
    assert seen["max_frames"] >= 750
    assert (m["counted_down"], m["counted_up"], m["merge_gap_px"]) == (2, 1, 0)


def test_report_flags_a_file_whose_hash_is_not_the_registered_one(tmp_path, road_clip, monkeypatch):
    """A different file under the same name must not inherit the registered source and licence."""
    S = _script()
    path, _ = road_clip
    folder = tmp_path / "captures" / "p02_lane_detector"
    folder.mkdir(parents=True)
    (folder / "challenge_video.mp4").write_bytes(path.read_bytes())
    monkeypatch.setattr(S, "CAPTURES", tmp_path / "captures")
    monkeypatch.setattr(S, "REPORTS", tmp_path)
    row = next(r for r in S.main()["rows"] if r["file"] == "challenge_video.mp4")
    assert row["matches_register"] is False
