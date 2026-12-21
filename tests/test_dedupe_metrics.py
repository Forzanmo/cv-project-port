"""Tests for duplicate detection, the two-class metrics and the three-way split.

These guard three claims the results files make: that near-duplicates were
removed within class and not across it, that ROC-AUC is the real thing rather
than an approximation, and that adding a validation block did not move any
committed test number.
"""
from __future__ import annotations

import numpy as np
import pytest

from cvkit import dedupe, learn, metrics


def _noise(seed, h=64, w=64):
    return (np.random.default_rng(seed).random((h, w, 3)) * 255).astype(np.uint8)


# --------------------------------------------------------------------------- #
# dedupe
# --------------------------------------------------------------------------- #

def test_dhash_is_stable_and_distinguishes():
    a, b = _noise(1), _noise(2)
    assert dedupe.dhash(a) == dedupe.dhash(a.copy())
    assert dedupe.hamming(dedupe.dhash(a), dedupe.dhash(b)) > 10
    assert 0 <= dedupe.dhash(a) < 2 ** 64


def test_dhash_survives_recompression():
    """A JPEG round-trip must not look like a different picture."""
    import cv2
    img = cv2.GaussianBlur(_noise(3, 128, 128), (9, 9), 0)      # photo-like, not pure noise
    ok, buf = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, 70])
    assert ok
    again = cv2.imdecode(buf, cv2.IMREAD_COLOR)
    assert dedupe.hamming(dedupe.dhash(img), dedupe.dhash(again)) <= dedupe.DEFAULT_MAX_DISTANCE


def test_find_duplicates_keeps_first_of_each_group():
    a = _noise(4)
    imgs = [a, _noise(5), a.copy(), _noise(6), a.copy()]
    r = dedupe.find_duplicates(imgs)
    assert r["keep"] == [0, 1, 3] and r["drop"] == [2, 4]
    assert r["n_unique"] == 3 and r["n_duplicates"] == 2
    assert r["groups"] == [[0, 2, 4]]


def test_deduplicate_within_class_does_not_cross_labels():
    """A near-identical pair with different labels is a hard example, not a duplicate."""
    a = _noise(7)
    imgs, labels = [a, a.copy(), a.copy()], [0, 0, 1]
    _, kept_labels, _, rep = dedupe.deduplicate(imgs, labels, within_class=True)
    assert kept_labels == [0, 1], "the differently-labelled twin must survive"
    assert rep["n_duplicates"] == 1 and rep["dropped_by_class"] == {"0": 1}
    assert rep["scope"] == "within class"

    _, across_labels, _, rep2 = dedupe.deduplicate(imgs, labels, within_class=False)
    assert across_labels == [0] and rep2["n_duplicates"] == 2


def test_cross_class_collisions_counts_without_deleting():
    a = _noise(8)
    rep = dedupe.cross_class_collisions([a, a.copy(), _noise(9)], [0, 1, 1])
    assert rep["pairs"] == 1 and rep["images_involved"] == 2


def test_deduplicate_keeps_images_labels_and_paths_aligned():
    a = _noise(10)
    imgs = [a, _noise(11), a.copy()]
    labels, paths = [0, 1, 0], ["a.jpg", "b.jpg", "a_copy.jpg"]
    kept, kept_labels, kept_paths, _ = dedupe.deduplicate(imgs, labels, paths)
    assert len(kept) == len(kept_labels) == len(kept_paths) == 2
    assert kept_paths == ["a.jpg", "b.jpg"] and kept_labels == [0, 1]


# --------------------------------------------------------------------------- #
# metrics
# --------------------------------------------------------------------------- #

def test_roc_auc_matches_sklearn():
    sk = pytest.importorskip("sklearn.metrics")
    rng = np.random.default_rng(0)
    for _ in range(5):
        y = rng.integers(0, 2, 300)
        s = rng.random(300) * 0.6 + y * 0.3
        assert metrics.roc_auc(y, s) == pytest.approx(sk.roc_auc_score(y, s), abs=1e-9)


def test_roc_auc_handles_ties_and_one_class():
    assert metrics.roc_auc([0, 1, 0, 1], [0.5] * 4) == pytest.approx(0.5)
    assert np.isnan(metrics.roc_auc([1, 1, 1], [0.1, 0.2, 0.3]))
    assert metrics.roc_auc([0, 0, 1, 1], [0.1, 0.2, 0.8, 0.9]) == pytest.approx(1.0)


def test_binary_report_names_match_their_definitions():
    y = [1, 1, 1, 0, 0, 0, 0]
    p = [1, 1, 0, 0, 0, 0, 1]
    r = metrics.binary_report(y, p, positive=1)
    assert (r["tp"], r["fn"], r["tn"], r["fp"]) == (2, 1, 3, 1)
    assert r["sensitivity_recall"] == pytest.approx(2 / 3, abs=1e-4)
    assert r["specificity"] == pytest.approx(3 / 4, abs=1e-4)
    assert r["precision_ppv"] == pytest.approx(2 / 3, abs=1e-4)
    assert r["balanced_accuracy"] == pytest.approx((2 / 3 + 3 / 4) / 2, abs=1e-4)
    # sensitivity and specificity are the per-class recalls of the same matrix
    full = metrics.classification_report(y, p)
    assert full["per_class"]["recall"][1] == pytest.approx(r["sensitivity_recall"], abs=1e-4)
    assert full["per_class"]["recall"][0] == pytest.approx(r["specificity"], abs=1e-4)


def test_binary_report_respects_positive_class():
    y, p = [0, 0, 1], [0, 1, 1]
    assert metrics.binary_report(y, p, positive=1)["tp"] == 1
    assert metrics.binary_report(y, p, positive=0)["tp"] == 1
    assert metrics.binary_report(y, p, positive=0)["fn"] == 1


# --------------------------------------------------------------------------- #
# split3
# --------------------------------------------------------------------------- #

@pytest.mark.parametrize("n", [100, 306, 1959])
@pytest.mark.parametrize("seed", [0, 1, 7])
def test_split3_leaves_the_test_block_untouched(n, seed):
    """Committed accuracies must not move because a project started using validation."""
    tr, te = learn.split(n, 0.3, seed)
    tr0, va0, te0 = learn.split3(n, 0.3, 0.0, seed)
    assert np.array_equal(tr, tr0) and np.array_equal(te, te0) and len(va0) == 0

    tr1, va1, te1 = learn.split3(n, 0.3, 0.2, seed)
    assert np.array_equal(te, te1), "test block moved when validation was added"
    assert set(tr1) | set(va1) == set(tr), "validation was not carved out of train"
    assert not (set(va1) & set(te1)) and not (set(tr1) & set(te1))
    assert len(va1) > 0


# --------------------------------------------------------------------------- #
# lab 12b reproducibility
# --------------------------------------------------------------------------- #

def test_lab12b_reports_its_own_repeatability():
    """The lab must measure its nondeterminism rather than quote one lucky run."""
    from labs.m4_motion_segmentation import lab12b_background_subtraction as lab

    m = lab.run(n_frames=24, repeats=3).metrics
    rep = m["repeatability"]
    assert set(rep) == set(lab.METHODS)
    for method, r in rep.items():
        assert r["runs"] == 3
        assert len(r["per_run_mean_iou"]) == 3
        assert r["mean_iou_spread"] >= 0
        assert r["bit_reproducible"] == (r["mean_iou_spread"] == 0.0)
        # whatever the spread, it must stay inside the tolerance the lab publishes
        assert r["mean_iou_spread"] <= lab.IOU_TOLERANCE, (
            f"{method} varies by more than the tolerance the report claims")
    assert m["worst_spread_observed"] <= lab.IOU_TOLERANCE
    assert "never the best" in m["reproducibility_note"]


def test_lab12b_headline_is_the_mean_not_the_best_run():
    """Guards against quietly reporting max() over repeats."""
    from labs.m4_motion_segmentation import lab12b_background_subtraction as lab

    m = lab.run(n_frames=24, repeats=4).metrics
    for method, r in m["repeatability"].items():
        headline = m["by_method"][method]["mean_iou"]
        runs = r["per_run_mean_iou"]
        assert headline == pytest.approx(float(np.mean(runs)), abs=1e-4)
        if r["distinct_values"] > 1:
            assert headline <= max(runs) + 1e-9


# --------------------------------------------------------------------------- #
# dropped_examples must not publish the machine's folder layout
# --------------------------------------------------------------------------- #
def test_dropped_examples_are_relative_to_the_data_root():
    # Breaks if the report stores str(path) again: run 2eecd4d committed
    # "C:\\Users\\<name>\\...\\data\\deepfake\\fake\\hard_84_0011.jpg", which
    # leaks the owner's account name into a public results file.
    from cvkit.datasets import DATA

    a = _noise(1)
    imgs, labels = [a, a.copy(), _noise(2)], [0, 0, 1]
    paths = [DATA / "deepfake" / "fake" / "a.jpg",
             DATA / "deepfake" / "fake" / "b.jpg",
             DATA / "deepfake" / "real" / "c.jpg"]
    _, _, _, rep = dedupe.deduplicate(imgs, labels, paths=paths)
    assert rep["dropped_examples"] == ["deepfake/fake/b.jpg"]


def test_dropped_examples_outside_the_data_root_keep_only_the_file_name():
    a = _noise(3)
    paths = ["/home/someone/private/x.jpg", "/home/someone/private/y.jpg"]
    _, _, _, rep = dedupe.deduplicate([a, a.copy()], [0, 0], paths=paths)
    assert rep["dropped_examples"] == ["y.jpg"]
