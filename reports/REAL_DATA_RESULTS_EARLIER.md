# Earlier real-data result kept for reference: project 15

Project 15's dataset (Yonsei real-and-fake faces) is only distributed through Kaggle, which needs the owner's Kaggle
credentials, so the 17 December 2026 rerun in [`REAL_DATA_RESULTS.md`](REAL_DATA_RESULTS.md) could not include it.
This is that project's section from the earlier run, copied unchanged from the file as it stood at commit `f530c13`.

Limits of this entry: the run predates the provenance fields (no commit, backbone setting or dataset hash was recorded),
and its `fake_recall_by_difficulty` key `"real"` came from a version that scored the wrong class (fixed since; the
key is now one of easy, mid, hard or unknown). The headline accuracies (54.4% classical, 53.6% frozen MobileNetV3)
are not affected by that key, but they have not been reproduced. To rerun: add `KAGGLE_USERNAME` and `KAGGLE_KEY` as
Actions secrets and push a change to `.github/real-data-request.txt`.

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
