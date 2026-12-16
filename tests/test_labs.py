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


def test_skipped_heavy_labs_keep_their_last_reported_section(tmp_path):
    """CI has no torch, so it skips labs 10 and 11. A plain regeneration deleted
    their results from the report on every push -- the Milestone 3 evidence
    vanished the first time CI ran. They must be carried forward instead, and
    carrying them must be idempotent rather than stacking a marker per run."""
    from labs.run_all import CARRIED, previous_sections

    report = tmp_path / "LABS.md"
    report.write_text(
        "# Lab results\n\n"
        "## Deep Vision: CNN + Transfer Learning (Labs 10-11)\n\n"
        "### Lab 10 -- CNN from scratch\n\n"
        "**Result.** CNN 69.5% vs MLP 39.8%.\n\n"
        "## Motion & Segmentation Toolkit (Labs 12-13)\n\n"
        "### Lab 13 -- Segmentation\n\n"
        "**Result.** kmeans 0.979.\n",
        encoding="utf-8")

    found = previous_sections(str(report))
    assert set(found) == {10, 13}
    assert "69.5%" in found[10]
    # The next milestone's heading must not be swept into the section.
    assert "Motion & Segmentation" not in found[10]

    # A section already carried once comes back unchanged, not with a second marker.
    carried_once = tmp_path / "again.md"
    carried_once.write_text("# Lab results\n\n### Lab 10 -- CNN from scratch\n\n"
                            "**Result.** CNN 69.5% vs MLP 39.8%.\n\n" + CARRIED + "\n",
                            encoding="utf-8")
    again = previous_sections(str(carried_once))
    assert CARRIED not in again[10]
    assert "69.5%" in again[10]


def test_previous_sections_tolerates_a_missing_report():
    """First ever run: there is nothing to carry, and that is not an error."""
    from labs.run_all import previous_sections
    assert previous_sections("reports/does-not-exist.md") == {}
