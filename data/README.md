# Datasets (optional)

Nothing here is required: every project falls back to a synthetic scene, and says so in its metrics.
Datasets are git-ignored. Put them here to replace the synthetic stand-ins.

| Project | Folder | Source | Approx. size |
|---|---|---|---|
| 13 Leaf disease | `data/plantvillage/<class>/*.jpg` | https://github.com/attaullah/downsampled-plant-disease-dataset or PlantVillage on Kaggle | ~120 MB |
| 14 Arabic OCR | `data/ahcd/*.csv` | https://www.kaggle.com/datasets/mloey1/ahcd1 | ~6 MB |
| 15 Deepfake | `data/deepfake/{real,fake}/*.jpg` | https://www.kaggle.com/datasets/ciplab/real-and-fake-face-detection | ~215 MB |
| 17 Crowd | `data/shanghaitech/` | https://www.kaggle.com/datasets/tthien/shanghaitech (Part B) | ~330 MB |
| 18 Medical | auto-download | `pip install medmnist` (pneumoniamnist, ~4 MB) | ~4 MB |

Project 17 currently only uses its synthetic crowd generator; wiring ShanghaiTech's `.mat` head annotations is the
remaining step for real crowd data.
