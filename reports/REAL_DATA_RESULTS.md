# Results on real datasets

Generated locally by `scripts/real_data_results.py` (CI has no datasets). Projects not listed have no real data yet.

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
