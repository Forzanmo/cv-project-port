# Datasets (optional)

Nothing here is required: every project falls back to a synthetic scene, and says so in its metrics.
Datasets are git-ignored. Put them here to replace the synthetic stand-ins.

| Project | Folder | Source | Approx. size |
|---|---|---|---|
| 13 Leaf disease | `data/plantvillage/<class>/*.jpg` | https://github.com/attaullah/downsampled-plant-disease-dataset or PlantVillage on Kaggle | ~120 MB |
| 14 Arabic OCR | `data/ahcd/**/csv*Train{Images,Label}*.csv` (works with the unzipped Kaggle folder as-is) | https://www.kaggle.com/datasets/mloey1/ahcd1 | ~6 MB |
| 15 Deepfake | `data/deepfake/{real,fake}/*.jpg` | https://www.kaggle.com/datasets/ciplab/real-and-fake-face-detection | ~215 MB |
| 17 Crowd | `data/shanghaitech/ShanghaiTech/part_B/{train,test}_data/{images,ground-truth}` | https://www.kaggle.com/datasets/tthien/shanghaitech (Part B) | ~330 MB |
| 18 Medical | auto-download, or put `retinamnist.npz` / `pneumoniamnist.npz` in `data/` | `pip install medmnist`; files from https://medmnist.com (RetinaMNIST gives the 5 severity grades the stretch goal uses) | ~4-6 MB each |

Run `python scripts/real_data_results.py` after adding data to write `reports/REAL_DATA_RESULTS.md`.
