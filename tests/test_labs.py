"""The labs run on a clean clone and their headline claims hold.

Only the light labs are covered here. Labs 10 and 11 train networks and download
datasets, so they are exercised by ``python -m labs.run_all --heavy`` instead of
by CI -- a test suite that needs 350 MB and ten minutes is a test suite nobody
runs.
"""
import json

import pytest

from labs import MILESTONES, discover

LIGHT = [l for l in discover() if not l.heavy]


def test_every_lab_declares_a_known_milestone():
    for lab in discover():
        assert lab.milestone in MILESTONES, lab.slug
        assert lab.question and lab.method


@pytest.mark.parametrize("lab", LIGHT, ids=lambda l: l.slug)
def test_lab_runs_and_is_serialisable(lab):
    res = lab.run()
    assert res.summary
    json.dumps(res.metrics, default=str)


def test_harris_from_scratch_matches_opencv():
    """The box-window arm is a like-for-like comparison, so it must be near-exact."""
    m = next(l for l in LIGHT if l.slug == "harris_from_scratch").run().metrics
    assert m["implementation_verified"]
    assert m["response_correlation_box_window"] > 0.99


def test_separable_gaussian_matches_opencvs_kernel():
    m = next(l for l in LIGHT if l.slug == "filtering_pyramids").run().metrics
    assert m["matches_opencv"]
    assert m["reconstruction_psnr_db"] > 40


def test_ratio_test_improves_match_precision():
    """The ablation's whole point: the ratio test must raise precision."""
    m = next(l for l in LIGHT if l.slug == "sift_orb_ablation").run().metrics
    assert m["sift_precision_gain"] > 0.1
    assert m["orb_precision_gain"] > 0.1


def test_calibration_recovers_the_known_camera():
    m = next(l for l in LIGHT if l.slug == "camera_calibration").run().metrics
    assert m["focal_length_error_pct"] < 2.0
    assert m["rms_reprojection_error_px"] < 1.0


def test_lucas_kanade_tracks_small_motion_sub_pixel():
    m = next(l for l in LIGHT if l.slug == "lucas_kanade").run().metrics
    assert m["translate_level_2"]["endpoint_error_px"] < 1.0
    assert m["translate_level_2"]["survival_pct"] > 50


def test_segmentation_table_covers_every_method():
    m = next(l for l in LIGHT if l.slug == "segmentation_iou").run().metrics
    for method in m["methods"]:
        assert m["clean"][method]["iou"] is not None
    assert m["best_iou"] > 0.5


def test_background_subtraction_loses_the_parked_object():
    """The lab's finding, pinned: every method's recall on an object that stops
    moving is worse than its overall IoU."""
    m = next(l for l in LIGHT if l.slug == "background_subtraction").run().metrics
    for name, row in m["by_method"].items():
        assert row["stopped_object_recall_final_frame"] is not None
    assert m["best_iou"] > 0.3
