"""Before-and-after comparison of the 22 December 2026 improvement sprint.

    python scripts/experiment_comparison.py

Every number is read from a committed result file: "before" from the commit the sprint
started at, "after" from the working tree. Writes reports/FINAL_EXPERIMENT_COMPARISON.json.
"""
import json
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
BASE = "8f464b8"
OUT = ROOT / "reports" / "FINAL_EXPERIMENT_COMPARISON.json"


def before(path):
    return json.loads(subprocess.check_output(["git", "show", f"{BASE}:{path}"], cwd=ROOT).decode("utf-8"))


def after(path):
    return json.loads((ROOT / path).read_text(encoding="utf-8"))


def pick(m, keys):
    return {k: m[k] for k in keys if k in m}


def change(b, a):
    return {k: round(a[k] - b[k], 4) for k in b if k in a and isinstance(b[k], (int, float)) and isinstance(a[k], (int, float))}


def row(project, what, dataset, n_test, b, a, evidence, limits, **extra):
    return {"project": project, "change": what, "dataset": dataset, "n_test": n_test, "before": b, "after": a,
            "difference": change(b, a), "evidence": evidence, "limitations": limits, **extra}


def main():
    real = "reports/real_data_results.json"
    b = {r["id"]: r["metrics"] for r in before(real)["results"]}
    now = after(real)
    a = {r["id"]: r["metrics"] for r in now["results"]}
    foot_b = next(r for r in before("reports/public_footage_results.json")["rows"] if r["project"] == 16)
    clip = after("reports/P16_PUBLIC_CLIP_TRACKERS.json")
    art, sel = after("reports/P15_ARTEFACTS.json"), after("reports/P16_TRACKER_SELECTION.json")

    word = ("character_accuracy", "word_accuracy", "in_word_char_accuracy", "character_error_rate", "word_error_rate",
            "segmentation_exact_pct")
    real_word = ("word_accuracy", "word_accuracy_lexicon", "in_word_char_accuracy", "character_error_rate", "word_error_rate")
    two = ("accuracy", "balanced_accuracy", "sensitivity_recall", "specificity", "precision_ppv", "f1", "roc_auc", "pr_auc")
    old18 = {"accuracy": b[18]["learned_accuracy"], "balanced_accuracy": b[18]["balanced_accuracy"],
             "sensitivity_recall": b[18]["abnormal_recall_sensitivity"], "specificity": b[18]["normal_recall_specificity"],
             "precision_ppv": b[18]["abnormal_precision"], "f1": b[18]["abnormal_f1"]}
    count = ("counted_total", "counted_down", "counted_up")
    rows = [
        row(16, "comparison arm, not the default: long-memory MOG2, stacked-fragment joining, Kalman/Hungarian tracks", "Intel car-detection.mp4 (public clip)",
            clip["true_count"], {**pick(foot_b["metrics"], count), "abs_count_error": foot_b["abs_count_error"]},
            {**pick(clip["comparison_tracker"], count), "abs_count_error": clip["comparison_tracker"]["count_error"]},
            "reports/P16_PUBLIC_CLIP_TRACKERS.json",
            "one car-park clip, four cars; the tracker was designed after studying it and not rerun after its code moved",
            true_count=clip["true_count"], held_out_synthetic=sel["held_out"]),
        row(15, "full-resolution MobileNetV3 tiles, tuned head, identical re-encoding", art["data"], art["n_test"],
            pick(b[15]["binary_fake_vs_real"], two), pick(art["test"], two), "reports/P15_ARTEFACTS.json",
            "still weak; edited photographs, not video face swaps; dataset is Kaggle-only",
            confidence_95={k: art["test"][k] for k in ("balanced_accuracy_95ci", "roc_auc_95ci")},
            all_arms_on_training_data=art["arms_cross_validated_on_dev"]),
        row(14, "letters cut from words are trimmed to their ink (random letter strings)", "AHCD letters", a[14]["n_words"],
            pick(b[14], word), pick(a[14], word), "reports/REAL_DATA_RESULTS.md", "words composed from isolated letters"),
        row(14, "the same fix on real spellings", "AHCD letters, FrequencyWords spellings", a[14]["real_words"]["n_words"],
            pick(b[14]["real_words"], real_word), pick(a[14]["real_words"], real_word), "reports/REAL_DATA_RESULTS.md",
            "composed words; the lexicon holds every test word, so that score is closed-vocabulary"),
        row(18, "penalty and threshold chosen on training images", "RetinaMNIST, this project's split",
            a[18]["tuned"]["n_test"], old18, pick(a[18]["tuned"], two), "reports/REAL_DATA_RESULTS.md",
            "specificity falls; 28x28 images; not for clinical use",
            official_test_split={**pick(a[18]["tuned_official_split"], two), "n_test": a[18]["tuned_official_split"]["n_test"]}),
        row(13, "none (reproduced)", "PlantVillage 32x32", a[13]["n_test"], pick(b[13], ("learned_accuracy", "baseline_accuracy")),
            pick(a[13], ("learned_accuracy", "baseline_accuracy")), "reports/REAL_DATA_RESULTS.md", "class indices, not names"),
        row(17, "none (reproduced)", "ShanghaiTech Part B", a[17]["n_test_scenes"], pick(b[17], ("learned_mae", "baseline_mae")),
            pick(a[17], ("learned_mae", "baseline_mae")), "reports/REAL_DATA_RESULTS.md", "stills, so no change over time"),
    ]
    failed = [
        {"project": 15, "experiment": "DCT, residual, spectrum, LBP and colour features from raw files",
         "outcome": "apparent gain was mostly JPEG settings: ROC-AUC falls against fakes saved like the real photos"},
        {"project": 15, "experiment": "the same features after re-encoding, alone or fused with MobileNetV3",
         "outcome": "did not beat MobileNetV3 alone in cross-validation"},
        {"project": 16, "experiment": "the new tracker on the synthetic junction",
         "outcome": "worse than the original on held-out seeds, so it stays a comparison arm"},
        {"project": 16, "experiment": "exposure compensation", "outcome": "no benefit on tuning seeds; left off"},
        {"project": 16, "experiment": "second selection round with a wider gap range", "outcome": "stopped before finishing; not used"},
        {"project": 16, "experiment": "making the new tracker project 16's default",
         "outcome": "reverted: the rerun of its committed seed and footage results was stopped before finishing"},
        {"project": 14, "experiment": "training on the full AHCD file and testing on its separate-writer file",
         "outcome": "stopped before finishing; the mode was removed"}]
    prov = now["provenance"]
    OUT.write_text(json.dumps({"base_commit": BASE, "real_data_run": pick(prov, ("runner", "commit", "generated_utc", "seed")),
                               "experiments": rows, "failed_or_unfinished": failed}, indent=1), encoding="utf-8")
    for r in rows:
        print(r["project"], r["before"], "->", r["after"])


if __name__ == "__main__":
    main()
