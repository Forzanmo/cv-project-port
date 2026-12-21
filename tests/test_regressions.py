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



@pytest.fixture(scope="module")
def junction_runs():
    return [registry.get(16).run(seed=s).metrics for s in range(4)]


def test_vehicle_classifier_beats_the_old_per_vehicle_accuracy_over_four_seeds(junction_runs):
    """The classifier was trained on ground-truth boxes but scored on MOG2 boxes,
    which are shorter and split large vehicles, so the footprint it learned did
    not match the one it was shown: 57.1% per vehicle at seed 0 and no car ever
    found. Breaks if training goes back to boxes the detector never produces."""
    accs = [m["per_vehicle_class_accuracy_pct"] for m in junction_runs]
    assert None not in accs
    assert sum(accs) / len(accs) > 57.1, accs


def test_vehicle_classifier_finds_the_car_at_seed_0(junction_runs):
    m = junction_runs[0]
    assert m["true_by_class"]["car"] == 1
    assert m["counted_by_class"]["car"] >= 1, m["counted_by_class"]

def test_leaf_classifier_saves_and_reloads_for_inference(tmp_path):
    """Project 13 can save its head and classify a new photo from the saved file."""
    from cvkit import datasets
    from projects.m3_deep_vision import p13_leaf_disease as p13

    model = tmp_path / "leaf_head.npz"
    trained = p13.run(max_per_class=40, save_model=str(model), seed=0)
    assert model.exists() and trained.metrics["saved_model"] == str(model)
    images, _, _ = datasets.synthetic_binary("leaf", 2, 1)
    photo = tmp_path / "leaf.png"
    import cv2
    cv2.imwrite(str(photo), images[0])
    pred = p13.run(model=str(model), image=str(photo))
    assert pred.metrics["mode"] == "inference from saved model"
    assert pred.metrics["prediction"] in trained.metrics["classes"]
    assert abs(sum(t["probability"] for t in pred.metrics["top3"]) - 1) < 1e-6 or len(trained.metrics["classes"]) > 3


def test_leaf_classifier_rejects_a_mismatched_names_file(tmp_path):
    from projects.m3_deep_vision import p13_leaf_disease as p13

    names = tmp_path / "names.txt"
    names.write_text("only_one\n", encoding="utf-8")
    import pytest
    with pytest.raises(ValueError):
        p13.run(max_per_class=20, class_names_file=str(names))


def test_deepfake_difficulty_tiers_are_never_invented():
    from projects.m3_deep_vision import p15_deepfake as p15

    assert set(p15.DIFFICULTY_TIERS) == {"easy", "mid", "hard"}
    res = p15.run(max_per_class=40, frames_per_video=5)
    assert "pseudo-videos" in res.metrics["video_level_definition"]


def test_produce_sizer_back_projects_through_the_card():
    from projects.m2_camera_pipeline import p08_produce_sizer as p08

    for seed in range(3):
        m = p08.run(seed=seed).metrics
        assert m["measured"] and m["scale_method"].startswith("card homography")
        assert m["pct_error"] < 5, m


def test_produce_sizer_refuses_a_reference_that_is_not_a_card():
    import cv2
    from cvkit import synth
    from projects.m2_camera_pipeline import p08_produce_sizer as p08

    img, _ = synth.produce_photo(0, diameter_mm=60)
    # cover most of the card so only a thin strip shows: wrong aspect, must be refused
    h, w = img.shape[:2]
    cv2.rectangle(img, (w - 320, h - 240), (w - 10, h - 60), (236, 236, 232), -1)
    m = p08.run(image=img).metrics
    assert m["measured"] is False and "aspect" in m["reason"]


def test_produce_sizer_rejects_invalid_reference_lengths():
    import pytest
    from projects.m2_camera_pipeline import p08_produce_sizer as p08

    with pytest.raises(ValueError):
        p08.run(reference_mm=0)
    with pytest.raises(ValueError):
        p08.run(mm_per_px=-1)


def test_isp_keeps_red_red_for_every_bayer_pattern():
    """OpenCV's Bayer code names are offset by one pixel; a swapped mapping turns red blue."""
    import numpy as np
    from cvkit import imaging

    img = np.zeros((64, 64, 3), np.uint8)
    img[..., 2], img[..., 1], img[..., 0] = 200, 60, 20          # red in BGR
    for pat in ("RGGB", "BGGR", "GRBG", "GBRG"):
        raw = imaging.simulate_bayer(img, pattern=pat, black_level=0, noise_sigma=0)
        b, g, r = imaging.isp_pipeline(raw, black_level=0, pattern=pat)["demosaic"][32, 32]
        assert r > 100 and b < 30, (pat, b, g, r)


def test_isp_accepts_a_real_16bit_mosaic(tmp_path):
    import numpy as np
    from cvkit import imaging
    from projects.m2_camera_pipeline import p11_isp_demo as p11

    img = np.zeros((48, 64, 3), np.uint8)
    img[..., 2] = 180
    mosaic = imaging.simulate_bayer(img, black_level=0, noise_sigma=0).astype(np.uint16) * 4 + 64
    path = tmp_path / "frame.npy"
    np.save(path, mosaic)
    m = p11.run(raw=str(path), black_level=64, white_level=1023).metrics
    assert m["input"] == "real RAW Bayer mosaic" and m["raw_dtype"] == "uint16"
    assert m["raw_shape"] == [48, 64]


def test_capture_runner_records_results_and_never_invents_truth(tmp_path, monkeypatch):
    """Exercises scripts/captures.py on a generated stand-in; this is a code test, not evidence."""
    import importlib.util
    import json
    import cv2
    from cvkit import synth

    cap, rep = tmp_path / "captures", tmp_path / "reports"
    (cap / "p08_produce_sizer").mkdir(parents=True)
    rep.mkdir()
    for i, d in enumerate((55.0, 70.0)):
        img, _ = synth.produce_photo(i, diameter_mm=d)
        cv2.imwrite(str(cap / "p08_produce_sizer" / f"fruit{i}.jpg"), img)
    (cap / "p08_produce_sizer" / "truth.csv").write_text("file,true_diameter_mm\nfruit0.jpg,55\n")
    monkeypatch.setenv("CVKIT_CAPTURES", str(cap))
    monkeypatch.setenv("CVKIT_REPORTS", str(rep))
    spec = importlib.util.spec_from_file_location("captures", "scripts/captures.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    manifest = mod.check()
    p8 = next(p for p in manifest["projects"] if p["project"] == 8)
    assert p8["found"] == 2 and p8["status"] == "below brief minimum"
    assert next(p for p in manifest["projects"] if p["project"] == 1)["status"] == "missing"
    mod.run()
    rows = json.loads((rep / "captured_results.json").read_text())["rows"]
    by = {r["input"].split("/")[-1]: r for r in rows}
    assert by["fruit0.jpg"]["ground_truth"] == "supplied" and by["fruit0.jpg"]["abs_error_vs_true_diameter_mm"] < 3
    assert by["fruit1.jpg"]["ground_truth"] == "no ground truth"
    assert "abs_error_vs_true_diameter_mm" not in by["fruit1.jpg"]


def test_project15_headline_has_no_pseudo_video_vote():
    """The pseudo-video vote groups held-out frames by true class, so it is a
    simulation, not a video result. It stays in the metrics, labelled, and out
    of the headline, which reports ROC-AUC and balanced accuracy instead."""
    m = registry.get(15).run()
    assert "vote" not in m.summary.lower()
    assert "ROC-AUC" in m.summary and "balanced accuracy" in m.summary
    assert m.metrics["video_level_is_simulated"] is True


def test_project18_headline_leads_with_the_majority_baseline():
    """A skewed medical set: the headline must show the always-normal baseline,
    balanced accuracy and sensitivity before the plain accuracy delta."""
    m = registry.get(18).run()
    s = m.summary.replace("[SMOKE TEST on synthetic data, not a result] ", "")
    assert s.startswith("Always-normal baseline")
    assert "balanced accuracy" in s and "sensitivity" in s.lower()
    assert "balanced_accuracy" in m.metrics
