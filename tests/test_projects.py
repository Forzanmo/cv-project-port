"""Every project runs on a clean clone, with no data checked in, and returns
JSON-serialisable metrics. This is the test CI leans on."""
import json

import numpy as np
import pytest

from cvkit import registry

IDS = list(range(1, 19))


@pytest.mark.parametrize("pid", IDS)
def test_project_runs_and_is_serialisable(pid):
    r = registry.get(pid).run()
    assert r.summary
    json.dumps(r.metrics)


def test_document_scanner_finds_the_page_accurately():
    m = registry.get(1).run(seed=3).metrics
    assert m["page_found"] and m["corner_error_px"] < 5


def test_hough_corner_fallback_finds_the_page():
    m = registry.get(1).run(seed=3, use_hough=True).metrics
    assert m["page_found"] and m["corner_error_px"] < 10


def test_bubble_grader_reads_marks_correctly():
    assert registry.get(5).run().metrics["mark_reading_accuracy_pct"] >= 95


def test_coin_counter_finds_every_coin():
    assert registry.get(4).run().metrics["count_correct"]


def test_panorama_recovers_shuffled_order():
    assert registry.get(3).run(shuffle=True).metrics["order_recovered"] is True


def test_hdr_reduces_clipping():
    m = registry.get(10).run().metrics
    assert m["clipped_pct_hdr"] < m["clipped_pct_single"]


def test_synthetic_data_is_never_presented_as_a_result():
    # With a real dataset present a project reports real numbers; without one it
    # must say it is a smoke test. Either way the flag and the summary must agree.
    for pid in (13, 14, 15, 18):
        r = registry.get(pid).run()
        assert ("SMOKE TEST" in r.summary) == (r.metrics["is_real_data"] is False)


def test_medical_reports_the_majority_baseline():
    m = registry.get(18).run().metrics
    assert m["always_predict_normal_accuracy"] > 0.5
    assert "abnormal_recall_sensitivity" in m


def test_enhancement_helps_night_documents():
    p = registry.get(1)
    off = np.mean([p.run(seed=s, condition="night").metrics["ink_iou_vs_clean"] for s in range(3)])
    on = np.mean([p.run(seed=s, condition="night", enhance=True).metrics["ink_iou_vs_clean"] for s in range(3)])
    assert on > off
