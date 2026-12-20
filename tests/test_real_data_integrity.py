"""Integrity checks on the committed real-data results.

These do not rerun the models. They check that the numbers already committed in
``reports/real_data_results.json`` are internally consistent -- that confusion
matrices add up to the sample counts claimed next to them, and that the
per-difficulty breakdown of project 15 is keyed on the dataset's real tiers.
That is the part a reader cannot verify by eye, and the part that was wrong
before: project 15's per-difficulty recall used to score the wrong class.

Most of this runs without the datasets, because it reads the committed results
rather than the images. The two tests that do need a dataset say so and skip.
"""
from __future__ import annotations

import json
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
RESULTS = ROOT / "reports" / "real_data_results.json"
DEEPFAKE = ROOT / "data" / "deepfake"

# What the Yonsei real-and-fake-faces set actually ships, counted from the
# distributed folders: the fake class is named by how hard the swap is to spot.
YONSEI_FAKE_TIERS = {"easy": 240, "mid": 480, "hard": 240}


def _results() -> dict:
    doc = json.loads(RESULTS.read_text(encoding="utf-8"))
    return {r["id"]: r for r in doc["results"]}


def _metrics(pid: int) -> dict:
    res = _results()
    if pid not in res:
        pytest.skip(f"project {pid} has no committed real-data run")
    return res[pid]["metrics"]


# --------------------------------------------------------------------------- #
# provenance
# --------------------------------------------------------------------------- #

def test_every_real_data_result_declares_its_provenance():
    """A number without a commit, a dataset hash and a device is not evidence."""
    doc = json.loads(RESULTS.read_text(encoding="utf-8"))
    prov = doc["provenance"]
    for field in ("generated_utc", "commit", "working_tree_clean", "python", "seed", "datasets"):
        assert field in prov, f"provenance is missing {field}"
    assert len(prov["commit"]) == 40, "commit should be a full sha"
    assert prov["working_tree_clean"] is True, "results were generated from a dirty tree"
    for name, info in prov["datasets"].items():
        assert len(info["sha256"]) == 64, f"{name} has no usable hash"
    # the compute block is what tells a reader a GPU run and a CPU run apart
    assert "device" in prov["compute"] and "torch" in prov["compute"]


# --------------------------------------------------------------------------- #
# project 15: the per-difficulty breakdown
# --------------------------------------------------------------------------- #

def test_p15_difficulty_tiers_are_the_datasets_own():
    """The breakdown must be keyed on real tiers, never on an 'unknown' bucket."""
    m = _metrics(15)
    tiers = m["fake_recall_by_difficulty"]
    assert set(tiers) == set(YONSEI_FAKE_TIERS), (
        f"expected the dataset's three tiers, got {sorted(tiers)}")
    assert "unknown" not in tiers, "some filenames did not parse to a tier"
    for tier, recall in tiers.items():
        assert 0.0 <= recall <= 1.0, f"{tier} recall {recall} is not a rate"


def test_p15_difficulty_recall_scores_the_fake_class():
    """Guards the bug this breakdown had: it used to score the wrong class.

    Fake recall per tier must average out, weighted by each tier's share of the
    fake class, to roughly the overall fake sensitivity. If the breakdown scored
    the real class instead, these two would sit on opposite sides of 0.5.
    """
    m = _metrics(15)
    tiers = m["fake_recall_by_difficulty"]
    total = sum(YONSEI_FAKE_TIERS.values())
    weighted = sum(tiers[t] * n / total for t, n in YONSEI_FAKE_TIERS.items())
    sensitivity = m["binary_fake_vs_real"]["sensitivity_recall"]
    assert m["binary_fake_vs_real"]["positive_class_name"] == "fake"
    assert m["fake_class_index"] == 0
    # the test split is not stratified by tier, so this is a sanity band, not equality
    assert abs(weighted - sensitivity) < 0.05, (
        f"tier-weighted fake recall {weighted:.4f} is nowhere near the reported "
        f"fake sensitivity {sensitivity:.4f}: the breakdown is scoring the wrong class")


def test_p15_confusion_matrix_agrees_with_its_own_rates():
    m = _metrics(15)
    b = m["binary_fake_vs_real"]
    tp, tn, fp, fn = b["tp"], b["tn"], b["fp"], b["fn"]
    assert tp + tn + fp + fn == m["n_test"], "confusion matrix does not cover the test block"
    assert b["accuracy"] == pytest.approx((tp + tn) / m["n_test"], abs=5e-4)
    assert b["sensitivity_recall"] == pytest.approx(tp / (tp + fn), abs=5e-4)
    assert b["specificity"] == pytest.approx(tn / (tn + fp), abs=5e-4)
    # the headline accuracy and the two-class accuracy are the same measurement
    assert m["learned_accuracy"] == pytest.approx(b["accuracy"], abs=5e-4)


@pytest.mark.skipif(not DEEPFAKE.exists(), reason="Yonsei deepfake set not imported on this machine")
def test_p15_tier_counts_match_the_distributed_dataset():
    """The tier weights above are not folklore: count them off the real folders."""
    counts: dict[str, int] = {}
    for f in (DEEPFAKE / "fake").iterdir():
        counts[f.name.split("_")[0].lower()] = counts.get(f.name.split("_")[0].lower(), 0) + 1
    assert counts == YONSEI_FAKE_TIERS, f"dataset tiers have changed: {counts}"
    reals = [f for f in (DEEPFAKE / "real").iterdir()]
    assert all(f.name.lower().startswith("real") for f in reals)


# --------------------------------------------------------------------------- #
# project 7: the annotated car parks
# --------------------------------------------------------------------------- #

def test_p07_stills_metrics_add_up_to_the_annotated_bays():
    """Every scored bay must be accounted for by the confusion matrix."""
    m = _metrics(7)
    st = m["stills_evaluation"]
    pb = st["per_bay"]
    assert pb["tp"] + pb["tn"] + pb["fp"] + pb["fn"] == st["bays_scored"]
    assert pb["accuracy"] == pytest.approx(
        (pb["tp"] + pb["tn"]) / st["bays_scored"], abs=5e-4)
    assert pb["sensitivity_recall"] == pytest.approx(pb["tp"] / (pb["tp"] + pb["fn"]), abs=5e-4)
    assert pb["specificity"] == pytest.approx(pb["tn"] / (pb["tn"] + pb["fp"]), abs=5e-4)
    assert pb["balanced_accuracy"] == pytest.approx(
        (pb["sensitivity_recall"] + pb["specificity"]) / 2, abs=5e-4)


def test_p07_keeps_the_real_and_synthetic_arms_apart():
    """The 99% figure is the synthetic clip; the real stills are the 80% one.

    Reporting the clip number as if it were the real result would be the single
    most flattering mistake available in this project, so it is pinned here.
    """
    m = _metrics(7)
    assert m["is_real_data"] is True
    assert m["stills_evaluation"]["mode"] == "annotated stills"
    assert m["clip_evaluation"]["mode"] == "synthetic clip"
    # temporal cues cannot apply to 30 unrelated car parks, and must say so
    assert m["stills_evaluation"]["temporal_cues_applicable"] is False
    assert m["clip_evaluation"]["temporal_cues_applicable"] is True
    assert m["stills_evaluation"]["per_bay"]["accuracy"] < m["clip_evaluation"]["per_bay_accuracy_pct"] / 100


def test_p07_held_out_threshold_is_scored_on_held_out_frames():
    """A global threshold fitted and scored on the same frames would be a leak."""
    m = _metrics(7)
    g = m["stills_evaluation"]["global_threshold_comparison"]
    assert "even index" in g["fitted_on"] and "odd" in g["scored_on"]
    h = g["held_out"]
    assert h["tp"] + h["tn"] + h["fp"] + h["fn"] > 0
    assert 0.0 <= h["roc_auc"] <= 1.0


# --------------------------------------------------------------------------- #
# a missing dataset must not delete a committed result
# --------------------------------------------------------------------------- #

def _load_script():
    import importlib.util

    spec = importlib.util.spec_from_file_location(
        "real_data_results", ROOT / "scripts" / "real_data_results.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_carry_forward_keeps_projects_whose_data_was_not_found():
    """Run 50133138382 deleted projects 7 and 15 because the runner lacked their
    data. Whatever a run cannot measure, it must keep."""
    R = _load_script()
    previous = {7: {"id": 7, "title": "Parking", "summary": "s", "metrics": {},
                    "carried_forward": {"runner": "local", "from_commit": "a" * 40}},
                15: {"id": 15, "title": "Deepfake", "summary": "s", "metrics": {},
                     "carried_forward": {"runner": "local", "from_commit": "a" * 40}}}
    carried = R.carry_forward([15, 7], previous)
    assert [e["id"] for e in carried] == [7, 15], "carried results must come back in id order"
    # a project that was never committed cannot be carried forward, and must not crash
    assert R.carry_forward([16], previous) == []
    assert R.carry_forward([], previous) == []


def test_previous_results_tags_every_entry_with_where_it_came_from(tmp_path):
    R = _load_script()
    doc = {"provenance": {"commit": "b" * 40, "generated_utc": "2026-12-17 17:24 UTC",
                          "runner": "local", "compute": {"device": "cuda", "torch": "2.15.0+cu132"},
                          "datasets": {"deepfake": {"sha256": "c" * 64, "files": 2041}}},
           "results": [{"id": 15, "title": "Deepfake", "summary": "s", "metrics": {"a": 1}}]}
    f = tmp_path / "real_data_results.json"
    f.write_text(json.dumps(doc), encoding="utf-8")
    got = R.previous_results(f)
    assert set(got) == {15}
    origin = got[15]["carried_forward"]
    assert origin["from_commit"] == "b" * 40
    assert origin["compute"]["device"] == "cuda"
    assert origin["runner"] == "local"


def test_carrying_forward_twice_does_not_nest_the_origin(tmp_path):
    """A carried entry keeps its first provenance, not the provenance of the run
    that carried it. Otherwise the origin drifts one run at a time."""
    R = _load_script()
    first = {"provenance": {"commit": "b" * 40, "generated_utc": "t1", "runner": "local",
                            "compute": {"device": "cuda"}, "datasets": {}},
             "results": [{"id": 15, "title": "Deepfake", "summary": "s", "metrics": {}}]}
    f = tmp_path / "r.json"
    f.write_text(json.dumps(first), encoding="utf-8")
    once = R.previous_results(f)
    # write it back out the way main() would, then read it again
    f.write_text(json.dumps({"provenance": {"commit": "d" * 40, "generated_utc": "t2",
                                            "runner": "GitHub Actions run 1", "compute": {"device": "cpu"},
                                            "datasets": {}},
                             "results": [once[15]]}), encoding="utf-8")
    twice = R.previous_results(f)
    assert twice[15]["carried_forward"]["from_commit"] == "b" * 40
    assert twice[15]["carried_forward"]["compute"]["device"] == "cuda"


def test_previous_results_treats_a_missing_file_as_empty(tmp_path):
    R = _load_script()
    assert R.previous_results(tmp_path / "nope.json") == {}


@pytest.mark.parametrize("text", ["{not json", "<<<<<<< HEAD\n{}\n=======\n{}\n>>>>>>> x\n", ""])
def test_previous_results_refuses_a_file_that_exists_but_does_not_parse(tmp_path, text):
    """R8: reading a broken file as empty would drop every project not measured this run."""
    R = _load_script()
    bad = tmp_path / "bad.json"
    bad.write_text(text, encoding="utf-8")
    with pytest.raises(ValueError, match="not valid JSON"):
        R.previous_results(bad)


def test_previous_results_reads_utf8_whatever_the_locale(tmp_path):
    R = _load_script()
    doc = {"provenance": {"commit": "b" * 40},
           "results": [{"id": 13, "title": "Plant – disease “leaf”", "summary": "é", "metrics": {}}]}
    f = tmp_path / "r.json"
    f.write_text(json.dumps(doc, ensure_ascii=False), encoding="utf-8")
    assert R.previous_results(f)[13]["title"] == "Plant – disease “leaf”"


def test_dataset_fingerprints_hash_posix_paths_in_codepoint_order(tmp_path):
    """R1: the hash must not depend on the OS path separator or its sort order."""
    import hashlib

    R = _load_script()
    ds = tmp_path / "ds"
    (ds / "sub").mkdir(parents=True)
    (ds / "sub" / "b.txt").write_bytes(b"2")
    (ds / "a.txt").write_bytes(b"1")
    (ds / "B.txt").write_bytes(b"3")
    got = R.dataset_fingerprints(tmp_path)["ds"]
    h = hashlib.sha256()
    for rel, data in sorted([("ds/B.txt", b"3"), ("ds/a.txt", b"1"), ("ds/sub/b.txt", b"2")]):
        h.update(rel.encode())
        h.update(data)
    assert got == {"sha256": h.hexdigest(), "files": 3}


def test_committed_results_say_which_projects_are_current():
    """Once the fix has run, the file must distinguish measured from carried."""
    doc = json.loads(RESULTS.read_text(encoding="utf-8"))
    prov = doc["provenance"]
    if "current_this_run" not in prov:
        pytest.skip("committed file predates the carry-forward fix")
    ids = {r["id"] for r in doc["results"]}
    named = len(prov["current_this_run"]) + len(prov["carried_forward"])
    assert named == len(ids), "every result must be either measured here or marked as carried"
    for r in doc["results"]:
        if "carried_forward" in r:
            assert r["carried_forward"]["from_commit"], "a carried result with no origin"


# --------------------------------------------------------------------------- #
# --only reruns just the named projects and carries the rest forward
# --------------------------------------------------------------------------- #

class _FakeProject:
    def __init__(self, pid, needs_dataset=True, real=True):
        self.id, self.title, self.needs_dataset, self.real, self.calls = pid, f"P{pid}", needs_dataset, real, 0

    def run(self):
        self.calls += 1

        class _R:
            metrics = {"is_real_data": self.real}
        return _R()


class _FakeP14:
    """Project 14 as measure() sees it: a headline run plus a real-word run."""

    def __init__(self, word_list=True, real_error=FileNotFoundError("data/wordlists/ar_50k.txt not found")):
        self.id, self.title, self.needs_dataset, self.word_list, self.calls = 14, "P14", True, word_list, []
        self.real_error = real_error

    def run(self, **kw):
        self.calls.append(kw)
        if kw.get("word_source") == "real" and not self.word_list:
            raise self.real_error
        metrics = {"is_real_data": True, "word_accuracy": 0.2, "word_source": kw.get("word_source", "random")}
        if kw.get("word_source") == "real":
            metrics.update(word_accuracy=0.35, word_accuracy_lexicon=0.8, lexicon_size=2000, n_words=200,
                           lexicon="closed vocabulary, 2000-word lexicon")

        class _R:
            pass
        r = _R()
        r.metrics, r.summary = metrics, "Character accuracy 87.1%, word accuracy 20.0% (AHCD (real))."
        return r


def test_p14_records_real_words_beside_the_random_string_headline():
    """The headline stays the random-string score; the real-word scores sit beside it."""
    R = _load_script()
    p14 = _FakeP14()
    rows, _, _ = R.measure([p14], only={14})
    assert p14.calls == [{}, {"word_source": "real", "lexicon": True}]
    (_, r), = rows
    assert r.metrics["word_accuracy"] == 0.2 and r.metrics["word_source"] == "random"
    assert r.metrics["real_words"]["word_accuracy"] == 0.35
    assert r.metrics["real_words"]["word_accuracy_lexicon"] == 0.8
    assert r.summary.endswith("Real words: 35.0% without lexicon, 80.0% with a 2000-word "
                              "closed-vocabulary lexicon (200 words).")


def test_p14_without_the_word_list_keeps_its_headline_and_says_so():
    R = _load_script()
    rows, _, _ = R.measure([_FakeP14(word_list=False)], only={14})
    (_, r), = rows
    assert r.metrics["word_accuracy"] == 0.2
    assert r.metrics["real_words"].startswith("not measured: ")


def test_p14_with_an_unusable_word_list_keeps_its_headline_and_says_so():
    """A wrong or truncated word list must not abort the whole results script."""
    R = _load_script()
    p14 = _FakeP14(word_list=False, real_error=ValueError("no word in ar_50k.txt can be spelled"))
    rows, _, _ = R.measure([p14], only={14})
    (_, r), = rows
    assert r.metrics["word_accuracy"] == 0.2
    assert r.metrics["real_words"] == "not measured: no word in ar_50k.txt can be spelled"


def test_real_data_workflow_fetches_the_pinned_word_list():
    """Without the word list a runner rerun would drop the README's real-word claim."""
    wf = (ROOT / ".github/workflows/real-data.yml").read_text(encoding="utf-8")
    assert ("hermitdave/FrequencyWords/cdd980291e6cd9ab0e5b3b78b0fe1d1f64385c23/content/2018/ar/ar_50k.txt"
            in wf)
    assert "bbe98b4b92902b392bdefa2e555a108fdb42a5dd79d261674be5ab666229e19f" in wf
    assert "data/wordlists/ar_50k.txt" in wf


def test_only_runs_just_the_named_projects():
    """Breaks if --only is ignored: then project 13 would be rerun on this
    machine and its CI-measured entry replaced by a local one."""
    R = _load_script()
    p7, p13, p15 = _FakeProject(7), _FakeProject(13), _FakeProject(15)
    rows, missing, skipped = R.measure([p7, p13, p15], only={7, 15})
    assert [p.id for p, _ in rows] == [7, 15]
    assert missing == []
    assert [p.id for p in skipped] == [13]
    assert p13.calls == 0, "a project left out of --only must not be run at all"


def test_only_still_reports_a_named_project_whose_data_is_missing():
    R = _load_script()
    rows, missing, skipped = R.measure([_FakeProject(7, real=False), _FakeProject(13)], only={7})
    assert rows == [] and [p.id for p in missing] == [7] and [p.id for p in skipped] == [13]


def test_without_only_every_dataset_project_runs():
    R = _load_script()
    no_data_needed = _FakeProject(1, needs_dataset=False)
    rows, missing, skipped = R.measure([no_data_needed, _FakeProject(7), _FakeProject(16, real=False)], only=None)
    assert [p.id for p, _ in rows] == [7]
    assert [p.id for p in missing] == [16]
    assert skipped == [] and no_data_needed.calls == 0


@pytest.mark.parametrize("text, want", [("7,15", {7, 15}), (" 7 , 15 ", {7, 15}), ("15", {15})])
def test_parse_only_reads_a_comma_separated_id_list(text, want):
    assert _load_script().parse_only(text) == want


@pytest.mark.parametrize("text", ["", "7,x", "7,,15"])
def test_parse_only_rejects_anything_but_ids(text):
    with pytest.raises(ValueError):
        _load_script().parse_only(text)
