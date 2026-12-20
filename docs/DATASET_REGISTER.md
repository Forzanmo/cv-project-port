# Dataset register

Every dataset a result in this repository depends on, where it comes from, its licence terms as published by its
source, and whether a committed result actually used it. Datasets are git-ignored (`data/**`); only results and
hashes are committed. Licence lines summarise the source's own page: check that page before redistributing anything.

Status key: **Used** = a committed result file records a run on it. **Supported** = the code reads it, no committed
run. **Needed** = the brief asks for it and nothing has been captured yet.

## Public datasets

| Project | Dataset | Where it goes | Source | Licence / terms (per source) | Status | Evidence |
|---|---|---|---|---|---|---|
| 7 | Aerial car-park stills, 30 frames with drawn bay overlays | `data/parking/images/*.png` + `data/parking/annotations.json`, made by `python scripts/import_parking.py --images images.tar.gz --boxes boxes.tar.gz` | Hugging Face, repo name not recorded; tarballs `images.tar.gz` (7,831,395 bytes, SHA-256 `921b00553251c8cdee98328bc6e3237b4a6a176f347dab1aa4b6892d7bf239d7`) + `boxes.tar.gz` (36,525,926 bytes, SHA-256 `bd73804d21d98097b3f5f791e7fdd016c39755fdf6a2e489084e3fe33fffb655`) | Unknown: the source repository was not recorded, so its licence cannot be checked; do not redistribute the frames | Used | `reports/REAL_DATA_RESULTS.md` §7, rerun 19 Dec 2026 locally on CPU, SHA-256 of the imported folder in `reports/real_data_results.json` |
| 13 | PlantVillage, downsampled 32x32, 38 classes | `data/plant32.npz` | github.com/attaullah/downsampled-plant-disease-dataset | Derived from PlantVillage (Hughes & Salathé 2015, CC0 on the original release); check the derivative repo's own licence | Used | `reports/REAL_DATA_RESULTS.md` §13, rerun 19 Dec 2026 on GitHub Actions run 50500397979 (commit `037bd2a`), SHA-256 in `reports/real_data_results.json` |
| 13 | PlantVillage full-size | `data/plantvillage/<class>/*.jpg` | Kaggle PlantVillage mirrors | Per mirror | Supported | — |
| 14 | AHCD (Arabic Handwritten Characters) | `data/ahcd/` | github.com/mloey/Arabic-Handwritten-Characters-Dataset (the authors' CSV release; also on Kaggle as mloey1/ahcd1) | Per Kaggle page; cite El-Sawy et al. 2017 | Used | `reports/REAL_DATA_RESULTS.md` §14, rerun 19 Dec 2026 locally on CPU at `b53fdc6` after the word-bank fix, reproduced exactly on GitHub Actions run 50647059826 on 20 Dec (earlier: GitHub Actions run 50500397979, commit `037bd2a`), SHA-256 in `reports/real_data_results.json` |
| 14 (real words) | FrequencyWords Arabic frequency list `ar_50k.txt` (top 50,000 words from OpenSubtitles 2018) | `data/wordlists/ar_50k.txt` | github.com/hermitdave/FrequencyWords, `content/2018/ar/ar_50k.txt`, downloaded 20 Dec 2026 (last changed in commit `cdd9802`); 805,779 bytes, SHA-256 `bbe98b4b92902b392bdefa2e555a108fdb42a5dd79d261674be5ab666229e19f` | Content CC-BY-SA-4.0 (the repository's code is MIT); credit Hermit Dave and OpenSubtitles | Used | `reports/REAL_DATA_RESULTS.md` §14 (`real_words`), local CPU run 20 Dec 2026 at `eb1147b`, reproduced exactly on GitHub Actions run 50647059826: only words spelled with AHCD's 28 letters, 3-6 letters, the 2,000 most frequent |
| 15 | Real and Fake Face Detection (Yonsei CIPLab) | `data/deepfake/{real,fake}/` | kaggle.com/datasets/ciplab/real-and-fake-face-detection | Per Kaggle page; not FaceForensics++ (which needs an access request) | Used | `reports/REAL_DATA_RESULTS.md` §15, rerun 19 Dec 2026 locally on CPU, SHA-256 in `reports/real_data_results.json`. Kaggle-only, so a CI rerun needs `KAGGLE_USERNAME` and `KAGGLE_KEY` repository secrets |
| 17 | ShanghaiTech Part B | `data/shanghaitech/ShanghaiTech/part_B/` | the authors' Dropbox link in github.com/desenzhou/ShanghaiTechDataset (also on Kaggle as tthien/shanghaitech) | Research use; cite Zhang et al. CVPR 2016 | Used | `reports/REAL_DATA_RESULTS.md` §17, rerun 19 Dec 2026 on GitHub Actions run 50500397979 (commit `037bd2a`), SHA-256 in `reports/real_data_results.json` |
| 18 | RetinaMNIST (MedMNIST v2) | `data/retinamnist.npz` or auto-download | medmnist.com / Zenodo | CC BY 4.0 (MedMNIST v2); cite Yang et al. 2023 | Used | `reports/REAL_DATA_RESULTS.md` §18, rerun 19 Dec 2026 on GitHub Actions run 50500397979 (commit `037bd2a`), SHA-256 in `reports/real_data_results.json` |
| Lab 10 | CIFAR-10 | `data/cifar10/` (torchvision download) | cs.toronto.edu/~kriz/cifar.html | Free for research; cite Krizhevsky 2009 | Used | `reports/LABS.md`, rerun 17 Dec 2026 on GitHub Actions run 50014593871 |
| Lab 11 | Oxford Flowers-102 | `data/flowers102/` (torchvision download) | robots.ox.ac.uk/~vgg/data/flowers/102 | Research use; cite Nilsback & Zisserman 2008 | Used | `reports/LABS.md`, rerun 17 Dec 2026 on GitHub Actions run 50014593871 |
| 18 (alt.) | PneumoniaMNIST | `data/pneumoniamnist.npz` | medmnist.com | CC BY 4.0 | Supported | — |

No dataset file is committed. `scripts/real_data_results.py` now records a SHA-256 of each dataset it reads in
`reports/real_data_results.json`, so a rerun can be tied to the exact files. The folder hashes there changed on
20 Dec 2026 without the data changing: since `8dbf544` they hash POSIX relative paths, so a Windows run now gives the
same hash as Linux. The 19 Dec Windows run had hashed backslash paths.

## Self-captured data the briefs ask for

None has been captured yet. Every Tier 1 and Tier 2 result in `reports/SCOREBOARD.md` is on generated scenes and is
labelled "synthetic scene". Capturing is the owner's job; the steps, counts and file layout are in
[CAPTURE_CHECKLISTS.md](CAPTURE_CHECKLISTS.md), and `python scripts/captures.py check` then `run` turns the captures
into `reports/CAPTURED_RESULTS.md`.

| Project | Brief's data line | Folder | Minimum | Status |
|---|---|---|---|---|
| 1 | self-captured documents at varied angles and lighting, 30–50 | `data/captures/p01_document_scanner/` | 30 | Needed |
| 2 | dashcam-style clips (own or public) | `data/captures/p02_lane_detector/` | 2 | Needed |
| 3 | self-captured photo series, ~40% overlap | `data/captures/p03_panorama/<series>/` | 1 series | Needed |
| 4 | coins on a plain background | `data/captures/p04_coin_counter/` | 10 | Needed |
| 5 | printed template filled by volunteers, 10–20 sheets | `data/captures/p05_bubble_grader/<batch>/` | 1 batch | Needed |
| 6 | court from the stands or a fixed camera | `data/captures/p06_court_lines/` | 5 | Needed |
| 7 | fixed-camera car-park clip (own or public) | `data/captures/p07_parking/` | 1 | Needed |
| 8 | produce next to a ruler or card | `data/captures/p08_produce_sizer/` | 10 | Needed |
| 9 | ID/tag-style photos under harsh light | `data/captures/p09_id_rectifier/` | 10 | Needed |
| 10 | exposure brackets of high-contrast scenes | `data/captures/p10_hdr/<scene>/` | 1 scene | Needed |
| 11 | RAW or simulated-Bayer samples | `data/captures/p11_isp/` | 1 pair | Simulated Bayer met; real RAW Needed for the stretch |
| 12 | video of printed markers around campus | `data/captures/p12_ar_guide/` | 1 | Needed |
| 13 | ideally some local leaves | `data/captures/p13_leaves/` | optional | Needed (optional) |
| 14 | self-captured samples for the demo | `data/captures/p14_handwriting/` | optional | Needed (optional) |
| 16 | junction footage + a few hundred labelled crops | `data/captures/p16_vehicle_counter/` | 1 clip | Needed |
| 17 | any elevated-view crowd photo or video | `data/crowd.mp4` | 1 | Needed |

## Privacy

Self-captured photos can carry GPS coordinates in EXIF and faces or names in frame. `scripts/captures.py check`
lists every JPEG with GPS data. Strip it before committing any sample (for example `exiftool -all= file.jpg`), never
photograph a real national ID or passport for project 9 (make an ID-style card instead), and get consent from anyone
recognisable in a junction, parking or crowd clip before publishing a frame of it.
