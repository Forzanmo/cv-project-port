"""Regression tests for bugs found in the submission audit (2026-12-17).

Each test pins one bug so it cannot come back unnoticed."""
import cv2
import numpy as np
import pytest

from cvkit import registry, synth
from projects.m3_deep_vision.p18_medical import majority_baseline


# --- Project 18: the majority-class baseline must be measured on the test set ---

def test_majority_baseline_uses_the_test_partition_not_the_pool():
    # Pool: 70% class 0. Test subset: 9 of 12 are class 0 -> 75%.
    labels = [0] * 70 + [1] * 30
    test_idx = list(range(0, 9)) + [70, 71, 72]
    acc, cls = majority_baseline(labels, test_idx)
    assert cls == 0
    assert acc == pytest.approx(9 / 12)
    assert acc != pytest.approx(0.70)


def test_medical_baseline_matches_its_own_test_counts():
    m = registry.get(18).run().metrics
    counts = m["test_class_counts"]
    assert sum(counts) == m["n_test"]
    assert m["always_predict_normal_accuracy"] == pytest.approx(max(counts) / sum(counts), abs=1e-4)
    assert m["beats_majority_baseline"] == (m["learned_accuracy"] > m["always_predict_normal_accuracy"])
    assert "educational" in m["use_limitation"]


# --- Project 16: a supplied video must actually be read ---

def _write_clip(path, n=24, size=(320, 240)):
    frames, _ = synth.traffic_clip(n, seed=5)
    vw = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"MJPG"), 12.0, size)
    assert vw.isOpened(), "OpenCV cannot write MJPG/AVI in this environment"
    for f in frames:
        vw.write(cv2.resize(f, size))
    vw.release()
    return n, size


def test_vehicle_counter_consumes_the_supplied_video(tmp_path):
    clip = tmp_path / "junction.avi"
    n, (w, h) = _write_clip(clip)
    m = registry.get(16).run(video=str(clip)).metrics
    assert m["is_real_data"] is True
    assert "junction.avi" in m["data_source"]
    assert m["frames_read"] == n
    assert m["frame_size"] == [w, h]           # the synthetic junction is a different size
    assert m["fps_used"] == pytest.approx(12.0, abs=0.5)
    assert "true_total" not in m               # no ground truth is invented for a real clip


def test_vehicle_counter_rejects_a_missing_video(tmp_path):
    with pytest.raises(FileNotFoundError):
        registry.get(16).run(video=str(tmp_path / "missing.mp4"))


def test_vehicle_counter_trains_on_supplied_crops(tmp_path):
    rng = np.random.default_rng(0)
    for cls, shape in (("car", (40, 70)), ("bus", (60, 140))):
        d = tmp_path / "crops" / cls
        d.mkdir(parents=True)
        for i in range(6):
            cv2.imwrite(str(d / f"{i}.png"), rng.integers(0, 255, (*shape, 3), dtype=np.uint8))
    m = registry.get(16).run(crops_dir=str(tmp_path / "crops")).metrics
    assert m["classifier_trained_on"].startswith("real crops (12")


def test_vehicle_counter_separates_tally_and_per_vehicle_accuracy():
    m = registry.get(16).run().metrics
    assert "per_vehicle_class_accuracy_pct" in m and "class_correct_pct_definition" in m
