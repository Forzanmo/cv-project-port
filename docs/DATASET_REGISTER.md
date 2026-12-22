# Dataset register

Every dataset a result in this repository depends on, where it comes from, its licence terms as published by its
source, and whether a committed result actually used it. Datasets are git-ignored (`data/**`); only results and
hashes are committed. Licence lines summarise the source's own page: check that page before redistributing anything.

Status key: **Used** = a committed result file records a run on it. **Supported** = the code reads it, no committed
run. **Needed** = the brief asks for it and nothing has been captured yet.

## Public datasets

| Project | Dataset | Where it goes | Source | Licence / terms (per source) | Status | Evidence |
|---|---|---|---|---|---|---|
| 2 | Udacity `project_video.mp4`, daytime highway dashcam, 50.4 s, 1280x720 — public, not self-captured | `data/captures/p02_lane_detector/project_video.mp4` | `https://raw.githubusercontent.com/udacity/CarND-Advanced-Lane-Lines/master/project_video.mp4`, downloaded 20 Dec 2026 at commit `bdc7b23`; 25,268,015 bytes, SHA-256 `651949922042c223375d40bf8929def97dbb62c6ade651d1f5b08eea47127d5f` | MIT (github.com/udacity/CarND-Advanced-Lane-Lines/blob/master/LICENSE) | Used | `reports/PUBLIC_FOOTAGE_RESULTS.md`, local run 20 Dec 2026: lane-found rate and centre stability only, no ground truth |
| 2 | Udacity `challenge_video.mp4`, daytime highway dashcam with patched asphalt and an overpass, 16.1 s, 1280x720 — public, not self-captured | `data/captures/p02_lane_detector/challenge_video.mp4` | `https://raw.githubusercontent.com/udacity/CarND-Advanced-Lane-Lines/master/challenge_video.mp4`, downloaded 20 Dec 2026 at commit `bdc7b23`; 8,137,129 bytes, SHA-256 `81062ee3b472732828098c7798a6a459ff239e7add8e94de69042c806dd3369f` | MIT (same licence file) | Used | `reports/PUBLIC_FOOTAGE_RESULTS.md`, as above |
| 16 | Intel `car-detection.mp4`: public car-park aisle clip, not a road or junction, 4 vehicles, cars only; fixed overhead camera, 30.2 s, 768x432, 12.5 fps — public, not self-captured | `data/captures/p16_vehicle_counter/car-detection.mp4` (+ hand count in `truth.csv`: file, true_count) | `https://raw.githubusercontent.com/intel-iot-devkit/sample-videos/master/car-detection.mp4`, downloaded 20 Dec 2026 at commit `e9ab59c`; 2,811,553 bytes, SHA-256 `d31e0ebf194cc16e50eea784e7c3b0b1bb7976a4fb9b3fec26cb92a6704cca34` | CC BY 4.0 (github.com/intel-iot-devkit/sample-videos/blob/master/LICENSE); credit Intel IoT Devkit | Used | `reports/PUBLIC_FOOTAGE_RESULTS.md`, local run 20 Dec 2026. Hand count (in the git-ignored `truth.csv` as `car-detection.mp4,4`; recorded here so it can be checked): every vehicle crossing the line at y = 267 in the whole clip, from frames every 1 s plus a per-frame motion check — a white car moving up the frame at about 6 s, a red car up at about 16 s, a silver car down at about 17 s, a white car down at about 27 s; 4 cars, no other vehicle. A fallback: no public fixed camera on a road or junction with a clear licence was found. An earlier note here dismissed the same repository's `person-bicycle-car-detection.mp4` as showing one pedestrian; it also shows two cars (next row) |
| 16 (independent clip) | Intel `person-bicycle-car-detection.mp4`: car park seen from above, 2 cars, pedestrians and cyclists; 647 frames, 768x432, 12 fps. Public, not self-captured | `data/captures_public/person-bicycle-car-detection.mp4` | `https://raw.githubusercontent.com/intel-iot-devkit/sample-videos/master/person-bicycle-car-detection.mp4`, downloaded 22 Dec 2026; 6,031,199 bytes, SHA-256 `452b11b7e0efbd019f1d9570d0c790e90416ad4ad29eec6003872d08443140ef` | CC BY 4.0; credit Intel IoT Devkit | Used for evaluation only | `reports/P16_SCENE_SELECTION.json`, GitHub Actions run 51128113878. Hand count, fixed before any tracker ran: the line at y = 267 is crossed upwards by a pedestrian (about frame 40), a white car (about 190) and a green car (about 545); cyclists stay above it |
| Lab 6 / calibration | OpenCV `doc/pattern.png`, a 10x7-square checkerboard (9x6 inner corners), 1754x1240 px at 150 dpi (A4 landscape, 25.0 mm squares at 100% scale) | `data/captures/checkerboard_pattern.png` | `https://raw.githubusercontent.com/opencv/opencv/4.x/doc/pattern.png`, downloaded 20 Dec 2026 at commit `5a79b90`; 27,835 bytes, SHA-256 `7f5ce40e4fa457ad05d84b247f62ef1a3fc4f5fdb09f15a6c8c5a558784c59e7` | Apache 2.0 (OpenCV) | Supported | Printed target only; the calibration photos must be the owner's own |
| 7 | Aerial car-park stills, 30 frames with drawn bay overlays | `data/parking/images/*.png` + `data/parking/annotations.json`, made by `python scripts/import_parking.py --images images.tar.gz --boxes boxes.tar.gz` | Hugging Face, repo name not recorded; tarballs `images.tar.gz` (7,831,395 bytes, SHA-256 `921b00553251c8cdee98328bc6e3237b4a6a176f347dab1aa4b6892d7bf239d7`) + `boxes.tar.gz` (36,525,926 bytes, SHA-256 `bd73804d21d98097b3f5f791e7fdd016c39755fdf6a2e489084e3fe33fffb655`) | Unknown: the source repository was not recorded, so its licence cannot be checked; do not redistribute the frames | Used | `reports/REAL_DATA_RESULTS.md` §7, rerun 19 Dec 2026 locally on CPU, SHA-256 of the imported folder in `reports/real_data_results.json` |
| 13 | PlantVillage, downsampled 32x32, 38 classes | `data/plant32.npz` | github.com/attaullah/downsampled-plant-disease-dataset | Derived from PlantVillage (Hughes & Salathé 2015, CC0 on the original release); check the derivative repo's own licence | Used | `reports/REAL_DATA_RESULTS.md` §13, rerun 19 Dec 2026 on GitHub Actions run 50500397979 (commit `037bd2a`), SHA-256 in `reports/real_data_results.json` |
| 13 | PlantVillage full-size | `data/plantvillage/<class>/*.jpg` | Kaggle PlantVillage mirrors | Per mirror | Supported | — |
| 14 | AHCD (Arabic Handwritten Characters) | `data/ahcd/` | github.com/mloey/Arabic-Handwritten-Characters-Dataset (the authors' CSV release; also on Kaggle as mloey1/ahcd1) | Per Kaggle page; cite El-Sawy et al. 2017 | Used | `reports/REAL_DATA_RESULTS.md` §14, rerun 19 Dec 2026 locally on CPU at `b53fdc6` after the word-bank fix, reproduced exactly on GitHub Actions run 50647059826 on 20 Dec (earlier: GitHub Actions run 50500397979, commit `037bd2a`), SHA-256 in `reports/real_data_results.json` |
| 14 (real words) | FrequencyWords Arabic frequency list `ar_50k.txt` (top 50,000 words from OpenSubtitles 2018) | `data/wordlists/ar_50k.txt` | github.com/hermitdave/FrequencyWords, `content/2018/ar/ar_50k.txt`, downloaded 20 Dec 2026 (last changed in commit `cdd9802`); 805,779 bytes, SHA-256 `bbe98b4b92902b392bdefa2e555a108fdb42a5dd79d261674be5ab666229e19f` | Content CC-BY-SA-4.0 (the repository's code is MIT); credit Hermit Dave and OpenSubtitles | Used | `reports/REAL_DATA_RESULTS.md` §14 (`real_words`), local CPU run 20 Dec 2026 at `eb1147b`, reproduced exactly on GitHub Actions run 50647059826: only words spelled with AHCD's 28 letters, 3-6 letters, the 2,000 most frequent |
| 14 (real handwriting) | Egyptian Handwriting Dataset, set 1: 11,216 cropped word images, 2,823 different labels, 89 writers (7 children) | `data/egyptian_handwriting/egy_handwriting_dataset_set1.parquet` | huggingface.co/datasets/OmarMDiab/Egyptian-Handwriting-Dataset, revision `e84a1fc`, downloaded 22 Dec 2026; 121,157,193 bytes, not extracted, SHA-256 `b1b290e846a084dd96f8afacd17023a27706bb6fd91f977af072d8aa079c142c` | CC BY 4.0; credit Omar M. Diab | Used twice. Evaluation only: 1,000 images drawn with seed 0 from the 10,987 whose labels fit AHCD's 28 letters after folding | Training and testing the separate word reader: `reports/P14_WORD_READER.json`, run 51148472696. Evaluation: `reports/P14_HANDWRITING.json`, run 51128113878. No writer identifiers, and one writer wrote each word four times, so no writer-disjoint split can be built inside it. AHAWP (49 MB of words, CC BY-NC 3.0) was not downloaded: it holds only 10 different words |
| 15 | Real and Fake Face Detection (Yonsei CIPLab) | `data/deepfake/{real,fake}/` | kaggle.com/datasets/ciplab/real-and-fake-face-detection | Per Kaggle page; not FaceForensics++ (which needs an access request) | Used | `reports/REAL_DATA_RESULTS.md` §15, rerun 19 Dec 2026 locally on CPU, SHA-256 in `reports/real_data_results.json`. Kaggle-only, so a CI rerun needs `KAGGLE_USERNAME` and `KAGGLE_KEY` repository secrets. 1,081 real and 960 fake 600x600 photos; every real file uses one JPEG quantization table and 240 fakes use others, which leaks the class (`reports/P15_ARTEFACTS.json`) |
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
[OWNER_CAPTURE_CHECKLIST.md](OWNER_CAPTURE_CHECKLIST.md), and `python scripts/captures.py check` then `run` turns the captures
into `reports/CAPTURED_RESULTS.md`.

| Project | Brief's data line | Folder | Minimum | Status |
|---|---|---|---|---|
| 1 | self-captured documents at varied angles and lighting, 30–50 | `data/captures/p01_document_scanner/` | 30 | Needed |
| 2 | dashcam-style clips (own or public) | `data/captures/p02_lane_detector/` | 2 | Public day clips used (two Udacity clips, above); a night clip and own footage Needed |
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
| 16 | junction footage + a few hundred labelled crops | `data/captures/p16_vehicle_counter/` | 1 clip | Public car-park aisle fallback used (above); junction footage and labelled crops Needed |
| 17 | any elevated-view crowd photo or video | `data/crowd.mp4` | 1 | Needed |

## Privacy

Self-captured photos can carry GPS coordinates in EXIF and faces or names in frame. `scripts/captures.py check`
lists every JPEG with GPS data. Strip it before committing any sample (for example `exiftool -all= file.jpg`), never
photograph a real national ID or passport for project 9 (make an ID-style card instead), and get consent from anyone
recognisable in a junction, parking or crowd clip before publishing a frame of it.
