# Results on real datasets

Generated locally by `scripts/real_data_results.py` (CI has no datasets). Projects not listed have no real data yet.

## 13. Egyptian Crop Leaf-Disease Classifier

- Data: PlantVillage 32x32, 38 classes (real)
- classical features + kNN: 41.1% -> classical colour+LBP+HOG + linear head: 69.7% (delta +28.5%); data: PlantVillage 32x32, 38 classes (real).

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
 "learned_method": "classical colour+LBP+HOG + linear head",
 "learned_accuracy": 0.6965,
 "accuracy_delta": 0.2851,
 "macro_precision": 0.7057,
 "macro_recall": 0.7046,
 "macro_f1": 0.6963,
 "per_class_recall": [
  0.52,
  0.8846,
  0.7037,
  0.525,
  0.7826,
  0.75,
  0.7037,
  0.5278,
  0.8378,
  0.7,
  0.96,
  0.6341,
  0.6364,
  0.871,
  0.8276,
  0.9118,
  0.6364,
  0.9565,
  0.4516,
  0.5185,
  0.8846,
  0.5152,
  0.7222,
  0.75,
  0.7241,
  0.7308,
  0.6296,
  0.7179,
  0.7143,
  0.4828,
  0.3429,
  0.6333,
  0.2692,
  0.8077,
  0.7857,
  0.9048,
  0.9231,
  0.8966
 ],
 "n_train": 2660,
 "n_test": 1140,
 "is_real_data": true
}
```

## 14. Arabic OCR Character/Word Classifier

- Data: AHCD (real)
- Character accuracy 85.7%, word accuracy 22.5% (AHCD (real)).

```json
{
 "data_source": "AHCD (real)",
 "is_real_data": true,
 "character_accuracy": 0.8571,
 "word_accuracy": 0.225,
 "in_word_char_accuracy": 0.65,
 "segmentation_exact_pct": 92.5,
 "n_classes": 28,
 "backbone": "classical colour+LBP+HOG"
}
```

## 15. Deepfake / Face-Swap Frame Detector

- Data: real/fake faces (real)
- classical features + kNN: 56.3% -> classical colour+LBP+HOG + linear head: 57.8% (delta +1.5%); data: real/fake faces (real). Video-level vote accuracy 0.6615.

```json
{
 "data_source": "real/fake faces (real)",
 "n_images": 1960,
 "classes": [
  "real",
  "fake"
 ],
 "class_counts": [
  1000,
  960
 ],
 "baseline_method": "classical features + kNN",
 "baseline_accuracy": 0.5629,
 "learned_method": "classical colour+LBP+HOG + linear head",
 "learned_accuracy": 0.5782,
 "accuracy_delta": 0.0153,
 "macro_precision": 0.5775,
 "macro_recall": 0.5776,
 "macro_f1": 0.5775,
 "per_class_recall": [
  0.5928,
  0.5623
 ],
 "n_train": 1372,
 "n_test": 588,
 "is_real_data": true,
 "fake_recall_by_difficulty": {
  "easy": 0.443,
  "hard": 0.657,
  "mid": 0.574
 },
 "frame_accuracy": 0.5782,
 "video_level_accuracy": 0.6615,
 "videos_voted": 65
}
```

## 17. Hajj/Umrah Crowd Density Estimator

- Data: ShanghaiTech Part B (real)
- MAE baseline 68.51 -> learned 65.6 (mean true count 115.9); example scene safe.

```json
{
 "data_source": "ShanghaiTech Part B (real)",
 "is_real_data": true,
 "baseline_mae": 68.51,
 "learned_mae": 65.6,
 "baseline_rmse": 88.65,
 "learned_rmse": 85.99,
 "mean_true_count": 115.9,
 "n_test_scenes": 40,
 "n_train_scenes": 200,
 "density_status_example": "safe",
 "peak_cell_density_frac": 0.1,
 "max_rate_of_increase_per_step": 113.4,
 "rate_alert": true
}
```
