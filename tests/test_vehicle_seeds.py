"""scripts/vehicle_seeds.py records project 16 over several seeds, so a
per-vehicle accuracy in a README rests on more than one seed and on a file."""
import importlib.util
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def _load():
    spec = importlib.util.spec_from_file_location("vehicle_seeds", ROOT / "scripts" / "vehicle_seeds.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _m(acc, cars):
    return {"per_vehicle_class_accuracy_pct": acc, "per_vehicle_pairs": 7,
            "counted_by_class": {"car": cars}, "true_by_class": {"car": 1},
            "counted_total": 7, "true_total": 7, "classifier_backbone": "classical"}


def test_summary_averages_the_seeds_and_counts_seeds_with_no_car():
    s = _load().summarise({0: _m(57.1, 0), 1: _m(83.3, 0), 2: _m(20.0, 1), 3: _m(57.1, 0)})
    assert s["mean_per_vehicle_class_accuracy_pct"] == 54.4
    assert s["seeds"] == [0, 1, 2, 3]
    assert s["per_seed"]["2"]["per_vehicle_class_accuracy_pct"] == 20.0
    assert s["seeds_with_no_car_found"] == [0, 1, 3]



def test_a_seed_that_counts_no_vehicle_is_listed_not_averaged():
    """P16 reports None when no vehicle was counted; the mean must skip it and say so."""
    empty = _m(None, 0)
    s = _load().summarise({0: _m(50.0, 1), 1: empty, 2: _m(100.0, 1)})
    assert s["mean_per_vehicle_class_accuracy_pct"] == 75.0
    assert s["seeds_with_no_vehicle_scored"] == [1]


def test_all_seeds_without_a_vehicle_give_no_mean():
    s = _load().summarise({0: _m(None, 0)})
    assert s["mean_per_vehicle_class_accuracy_pct"] is None

def test_writing_a_label_keeps_the_other_label(tmp_path):
    R = _load()
    out = tmp_path / "P16_SEEDS.json"
    R.write_label(out, "before", {"mean_per_vehicle_class_accuracy_pct": 54.4})
    R.write_label(out, "after", {"mean_per_vehicle_class_accuracy_pct": 85.8})
    doc = json.loads(out.read_text(encoding="utf-8"))
    assert doc["before"]["mean_per_vehicle_class_accuracy_pct"] == 54.4
    assert doc["after"]["mean_per_vehicle_class_accuracy_pct"] == 85.8


def test_committed_after_measurement_is_of_the_current_p16_source():
    """Breaks when p16_vehicle_counter.py changes without rerunning
    scripts/vehicle_seeds.py --label after: the README's 4-seed number would
    then describe code that no longer exists."""
    import hashlib

    doc = json.loads((ROOT / "reports" / "P16_SEEDS.json").read_text(encoding="utf-8"))
    src = ROOT / "projects" / "m4_motion_segmentation" / "p16_vehicle_counter.py"
    current = hashlib.sha256(src.read_bytes().replace(b"\r\n", b"\n")).hexdigest()
    assert doc["after"]["provenance"]["p16_source_sha256"] == current


def test_provenance_says_whether_the_p16_source_is_the_commits():
    """Breaks if the file can again name a commit whose P16 code is not the code
    that ran: 66c347d holds the pre-fix classifier, so today's source must not match it."""
    import subprocess

    R = _load()
    head = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip()
    tracked_clean = subprocess.check_output(
        ["git", "status", "--porcelain", "--", str(R.SOURCE)], cwd=ROOT, text=True).strip() == ""
    assert R.source_matches_commit(head) is tracked_clean
    # The pre-fix classifier, as a literal: a shallow clone (CI) may not hold 66c347d.
    assert R.source_sha256() != "71a7e9ca82e635bd25f35e8759ca9270a795fdd6196b9cf38e6a5211081a05f5"
    has_old = subprocess.run(["git", "cat-file", "-e", "66c347d"], cwd=ROOT, capture_output=True).returncode == 0
    if has_old:
        assert R.source_matches_commit("66c347d") is False
