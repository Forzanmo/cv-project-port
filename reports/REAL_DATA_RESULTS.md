# Results on real datasets

Generated locally by `scripts/real_data_results.py` (CI has no datasets). Projects not listed have no real data yet.

> **Stale in part (17 Dec 2026).** This file was generated before four fixes and has not been regenerated,
> because the datasets are not in the repository. Until it is rerun with
> `CVKIT_BACKBONE=torch CVKIT_BACKBONE_STRICT=1 python scripts/real_data_results.py`:
> project 15's `fake_recall_by_difficulty` key `"real"` is from a run that scored the wrong class, project 18's
> `always_predict_normal_accuracy` (0.7016) is the whole-pool share, not the test-set baseline (74.7%, 56 of 75),
> and the file records no commit, backbone setting or dataset hash. See `docs/FINAL_SUBMISSION_AUDIT.md`.

## 13. Egyptian Crop Leaf-Disease Classifier

- Data: PlantVillage 32x32, 38 classes (real)
- classical features + kNN: 41.1% -> mobilenetv3_small_100 (frozen, ImageNet) + linear head: 85.3% (delta +44.1%); data: PlantVillage 32x32, 38 classes (real).

```json
{
 "data_source": "PlantVillage 32x32, 38 classes (real)",
 "n_images": 3800,
 "classes": [
  "class_0",
  "class_1",
  "class_2",
  "class_3",
  "class_4",
  "class_5",
  "class_6",
  "class_7",
  "class_8",
  "class_9",
  "class_10",
  "class_11",
  "class_12",
  "class_13",
  "class_14",
  "class_15",
  "class_16",
  "class_17",
  "class_18",
  "class_19",
  "class_20",
  "class_21",
  "class_22",
  "class_23",
  "class_24",
  "class_25",
  "class_26",
  "class_27",
  "class_28",
  "class_29",
  "class_30",
  "class_31",
  "class_32",
  "class_33",
  "class_34",
  "class_35",
  "class_36",
  "class_37"
 ],
 "class_counts": [
  100,
  100,
  100,
  100,
  100,
  100,
  100,
  100,
  100,
  100,
  100,
  100,
  100,
  100,
  100,
  100,
  100,
  100,
  100,
  100,
  100,
  100,
  100,
  100,
  100,
  100,
  100,
  100,
  100,
  100,
  100,
  100,
  100,
  100,
  100,
  100,
  100,
  100
 ],
 "baseline_method": "classical features + kNN",
 "baseline_accuracy": 0.4114,
 "learned_method": "mobilenetv3_small_100 (frozen, ImageNet) + linear head",
 "learned_accuracy": 0.8526,
 "accuracy_delta": 0.4412,
 "macro_precision": 0.8536,
 "macro_recall": 0.8566,
 "macro_f1": 0.8529,
 "per_class_recall": [
  0.84,
  0.8462,
  0.963,
  0.925,
  0.8696,
  0.7812,
  0.9259,
  0.7222,
  0.9459,
  0.7667,
  1.0,
  0.7561,
  0.8182,
  0.9355,
  0.9655,
  0.9706,
  0.9091,
  1.0,
  0.6452,
  0.8148,
  0.9615,
  0.7273,
  0.8889,
  0.9722,
  0.8276,
  0.9615,
  0.963,
  0.8974,
  0.8929,
  0.5862,
  0.5429,
  0.8,
  0.6154,
  0.8462,
  0.7857,
  0.9524,
  1.0,
  0.931
 ],
 "n_train": 2660,
 "n_test": 1140,
 "is_real_data": true
}
```

## 14. Arabic OCR Character/Word Classifier

- Data: AHCD (real)
- Character accuracy 87.1%, word accuracy 25.0% (AHCD (real)).

```json
{
 "data_source": "AHCD (real)",
 "is_real_data": true,
 "character_accuracy": 0.8714,
 "word_accuracy": 0.25,
 "in_word_char_accuracy": 0.7125,
 "segmentation_exact_pct": 92.5,
 "n_classes": 28,
 "backbone": "mobilenetv3_small_100 (frozen, ImageNet)"
}
```

## 15. Deepfake / Face-Swap Frame Detector

- Data: real/fake faces (real)
- classical features + kNN: 54.4% -> mobilenetv3_small_100 (frozen, ImageNet) + linear head: 53.6% (delta -0.9%); data: real/fake faces (real). Video-level vote accuracy 0.5625.

```json
{
 "data_source": "real/fake faces (real)",
 "n_images": 1960,
 "classes": [
  "fake",
  "real"
 ],
 "class_counts": [
  960,
  1000
 ],
 "baseline_method": "classical features + kNN",
 "baseline_accuracy": 0.5442,
 "learned_method": "mobilenetv3_small_100 (frozen, ImageNet) + linear head",
 "learned_accuracy": 0.5357,
 "accuracy_delta": -0.0085,
 "macro_precision": 0.5357,
 "macro_recall": 0.5357,
 "macro_f1": 0.5356,
 "per_class_recall": [
  0.5458,
  0.5256
 ],
 "n_train": 1372,
 "n_test": 588,
 "is_real_data": true,
 "fake_recall_by_difficulty": {
  "real": 0.526
 },
 "face_crop_stage": "Haar frontal-face cascade",
 "face_detection_rate": 0.8612,
 "dataset_pre_cropped": true,
 "frame_accuracy": 0.5357,
 "video_level_accuracy": 0.5625,
 "videos_voted": 64
}
```

## 17. Hajj/Umrah Crowd Density Estimator

- Data: ShanghaiTech Part B (real)
- MAE: baseline 68.51 -> hand-made 65.6 -> ridge on mobilenetv3_small_100 (frozen, ImageNet) cell features 30.76 (mean true count 115.9); example scene safe.

```json
{
 "data_source": "ShanghaiTech Part B (real)",
 "is_real_data": true,
 "baseline_method": "mean edge density x one global coefficient",
 "handcrafted_method": "ridge on 7 hand-made cell statistics",
 "density_method": "ridge on mobilenetv3_small_100 (frozen, ImageNet) cell features",
 "baseline_mae": 68.51,
 "handcrafted_mae": 65.6,
 "learned_mae": 30.76,
 "baseline_rmse": 88.65,
 "handcrafted_rmse": 85.99,
 "learned_rmse": 39.1,
 "mean_true_count": 115.9,
 "n_test_scenes": 40,
 "n_train_scenes": 200,
 "n_train_cells": 9600,
 "best_arm": "learned",
 "density_status_example": "safe",
 "peak_cell_density_frac": 0.07,
 "max_rate_of_increase_per_step": 127.7,
 "rate_source": "scenes ordered by true count (no video supplied)",
 "rate_alert": true
}
```

## 18. Medical Imaging Screening Classifier

- Data: retinamnist (real, 5 grades)
- classical features + kNN: 70.7% -> mobilenetv3_small_100 (frozen, ImageNet) + linear head: 72.0% (delta +1.3%); data: retinamnist (real, 5 grades). Sensitivity 73.7% vs a 'always normal' accuracy of 70.2%.

```json
{
 "data_source": "retinamnist (real, 5 grades)",
 "n_images": 248,
 "classes": [
  "no retinopathy",
  "retinopathy"
 ],
 "class_counts": [
  174,
  74
 ],
 "baseline_method": "classical features + kNN",
 "baseline_accuracy": 0.7067,
 "learned_method": "mobilenetv3_small_100 (frozen, ImageNet) + linear head",
 "learned_accuracy": 0.72,
 "accuracy_delta": 0.0133,
 "macro_precision": 0.6778,
 "macro_recall": 0.7256,
 "macro_f1": 0.6818,
 "per_class_recall": [
  0.7143,
  0.7368
 ],
 "n_train": 173,
 "n_test": 75,
 "is_real_data": true,
 "abnormal_recall_sensitivity": 0.7368,
 "normal_recall_specificity": 0.7143,
 "abnormal_precision": 0.4667,
 "always_predict_normal_accuracy": 0.7016,
 "beats_majority_baseline": true,
 "by_severity": {
  "0: 0": {
   "n_test": 56,
   "correct_pct": 71.4
  },
  "1: 1": {
   "n_test": 4,
   "correct_pct": 50.0
  },
  "2: 2": {
   "n_test": 4,
   "correct_pct": 100.0
  },
  "3: 3": {
   "n_test": 9,
   "correct_pct": 66.7
  },
  "4: 4": {
   "n_test": 2,
   "correct_pct": 100.0
  }
 }
}
```
