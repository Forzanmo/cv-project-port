"""Project 15's artefact features, and the tuned head projects 15 and 18 use."""
import cv2
import numpy as np
import pytest

from cvkit import forensics as F
from cvkit import learn, metrics


def _photo(seed=0, side=600):
    rng = np.random.default_rng(seed)
    return cv2.GaussianBlur(rng.integers(0, 255, (side, side, 3), dtype=np.uint8), (0, 0), 3)


def test_harmonise_gives_every_file_the_same_size_and_hides_its_jpeg_table(tmp_path):
    im = _photo()
    paths = []
    for q in (60, 95):
        p = tmp_path / f"{q}.jpg"
        cv2.imwrite(str(p), im, [cv2.IMWRITE_JPEG_QUALITY, q])
        paths.append(str(p))
    assert F.quant_signature(paths[0]) != F.quant_signature(paths[1])
    a, b = (F.artefact_features(cv2.imread(p))["dct"] for p in paths)
    ha, hb = (F.artefact_features(F.harmonise(cv2.imread(p)))["dct"] for p in paths)
    assert F.harmonise(im).shape == (F.SIDE, F.SIDE, 3)
    assert np.abs(ha - hb).mean() < np.abs(a - b).mean()


def test_features_are_finite_on_a_flat_image():
    for name, v in F.artefact_features(np.full((448, 448, 3), 128, np.uint8)).items():
        assert np.isfinite(v).all(), name


def test_a_local_noise_change_shows_in_the_regional_spread():
    im = _photo(1, 448)
    spliced = im.copy()
    spliced[:112, :112] = np.clip(spliced[:112, :112] + np.random.default_rng(0).normal(0, 12, (112, 112, 3)), 0, 255)
    n = len(F.artefact_features(im)["residual"]) // 3
    assert F.artefact_features(spliced)["residual"][2 * n:].sum() > F.artefact_features(im)["residual"][2 * n:].sum()


def test_tuned_head_threshold_raises_balanced_accuracy_on_skewed_overlapping_data():
    rng = np.random.default_rng(0)
    y = (rng.random(600) < 0.2).astype(int)
    X = rng.normal(0, 1, (600, 5)) + y[:, None] * 0.7
    head, t, rep = learn.fit_tuned_head(X[:400], y[:400], positive=1)
    p = head.predict_proba(X[400:])[:, 1]
    assert 0.1 <= t <= 0.9 and rep["n_train"] == 400 and "oof_scores" not in rep
    assert metrics.binary_report(y[400:], (p >= t).astype(int))["balanced_accuracy"] > 0.65


def test_tuned_head_works_when_the_positive_class_is_label_zero():
    rng = np.random.default_rng(1)
    y = np.repeat([0, 1], 60)
    X = rng.normal(0, 1, (120, 3)) + y[:, None] * 3
    head, t, rep = learn.fit_tuned_head(X, y, positive=0)
    p0 = head.predict_proba(X)[:, head.classes.index(0)]
    assert ((p0 >= t) == (y == 0)).mean() > 0.9 and rep["cv_balanced_accuracy"] > 0.9


def test_average_precision():
    assert metrics.average_precision([0, 0, 1, 1], [0.1, 0.2, 0.8, 0.9]) == pytest.approx(1.0)
    assert np.isnan(metrics.average_precision([0, 0], [0.1, 0.2]))


def test_medical_tuned_arm_never_selects_on_test_labels():
    """Corrupting every test label may change the scores but not the chosen penalty or threshold."""
    from projects.m3_deep_vision.p18_medical import tuned_arm
    rng = np.random.default_rng(3)
    y = (rng.random(300) < 0.3).astype(int)
    X = rng.normal(0, 1, (300, 6)) + y[:, None]
    tr, te = np.arange(200), np.arange(200, 300)
    broken = y.copy()
    broken[te] = 1 - broken[te]
    a, b = tuned_arm(X, y, tr, te, "x", grades=y), tuned_arm(X, broken, tr, te, "x", grades=broken)
    assert a["selection"] == b["selection"]
    assert a["balanced_accuracy"] > 0.6 > b["balanced_accuracy"]
    assert sum(g["n_test"] for g in a["correct_pct_by_grade"].values()) == 100


def test_committed_deepfake_experiment_chose_its_arm_without_the_test_set():
    import json
    from pathlib import Path
    doc = json.loads((Path(__file__).resolve().parent.parent / "reports/P15_ARTEFACTS.json").read_text(encoding="utf-8"))
    eligible = [r for r in doc["arms_cross_validated_on_dev"] if r["eligible"]]
    assert doc["chosen_arm"] == max(eligible, key=lambda r: r["cv_roc_auc_same_jpeg_table"])["arm"]
    assert not any("raw files" in r["arm"] for r in eligible)       # raw files leak their JPEG settings
    t = doc["test"]
    assert t["tp"] + t["tn"] + t["fp"] + t["fn"] == t["n_test"] == doc["n_test"]
