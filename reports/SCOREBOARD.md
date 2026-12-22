_Generated 2026-12-22 18:09 UTC by CI. Do not edit by hand._

## Real-data results (latest committed run)

From `reports/real_data_results.json`: commit `d621365`, generated 2026-12-22 16:59 UTC. Full detail in [`REAL_DATA_RESULTS.md`](REAL_DATA_RESULTS.md). This CI run did not rerun these; each headline is as that run wrote it.

| # | Project | Real-data result |
|---|---|---|
| 7 | Smart Parking Occupancy Counter | Real stills: 891 annotated bays over 30 car parks, edge cue per-bay accuracy 80.5% (sens 0.76 / spec 0.92), count MAE 4.867. Synthetic clip: per-bay accuracy 99.17%. _(carried forward from commit `522fe3e`, 2026-12-19 15:32 UTC)_ |
| 13 | Egyptian Crop Leaf-Disease Classifier | classical features + kNN: 41.1% -> mobilenetv3_small_100 (frozen, ImageNet) + linear head: 85.3% (delta +44.1%); data: PlantVillage 32x32, 38 classes (real). |
| 14 | Arabic OCR Character/Word Classifier | Character accuracy 87.1%, word accuracy 47.5% (AHCD (real)). Real words: 49.5% without lexicon, 83.5% with a 2000-word closed-vocabulary lexicon (200 words). |
| 15 | Deepfake / Face-Swap Frame Detector | classical features + kNN: 56.1% -> mobilenetv3_small_100 (frozen, ImageNet) + linear head: 55.1% (delta -1.0%); data: real/fake faces (real). Fake vs real: balanced accuracy 55.1%, ROC-AUC 0.560. _(carried forward from commit `522fe3e`, 2026-12-19 15:32 UTC)_ |
| 17 | Hajj/Umrah Crowd Density Estimator | MAE: baseline 68.51 -> hand-made 65.6 -> ridge on mobilenetv3_small_100 (frozen, ImageNet) cell features 30.76 (mean true count 115.9); example scene safe (relative level, not a safety limit). |
| 18 | Medical Imaging Screening Classifier | Always-normal baseline 68.3% vs learned 70.9% on the same test set; balanced accuracy 66.3%, sensitivity 53.6%, specificity 79.0%. classical features + kNN: 72.2% -> mobilenetv3_small_100 (frozen, ImageNet) + linear head: 70.9% (delta -1.3%); data: retinamnist (real, 5 grades). Research and educational use only; not a medical device and not validated for clinical screening or diagnosis. |

## All 18 projects (this CI run; synthetic unless marked real)

| # | Project | Tier | Status | Result | Data |
|---|---|---|---|---|---|
| 1 | Automatic Document & ID Scanner | 1 | pass | Page found by contour, mean corner error 1.41 px; output 771x556. | synthetic scene |
| 2 | Ring-Road Lane & Vehicle-Edge Detector | 1 | pass | Lane found in 100.0% of frames, mean centre error 14.61 px. | synthetic scene |
| 3 | Landmark & Campus Panorama Stitcher | 1 | pass | Stitched 4 images to 1463x426, RANSAC inliers 70.2%. | synthetic scene |
| 4 | Egyptian Currency Coin Counter & Sorter | 1 | pass | 7 coins worth EGP 5.00. | synthetic scene |
| 5 | Automated Bubble-Sheet Exam Grader | 1 | pass | Graded 11 sheets, mean 3.73/10, mark accuracy 100.0%. | synthetic scene |
| 6 | Sports Court Line Detector & Top-Down View | 1 | pass | Court found via colour segmentation; warped to top-down. Player at [16.2, 13.9] m. | synthetic scene |
| 7 | Smart Parking Occupancy Counter | 2 | pass | Synthetic clip: per-bay accuracy 99.17%. | synthetic scene |
| 8 | Photogrammetric Fruit & Produce Sizer | 2 | pass | Diameter 68.0 mm, ripe. | synthetic |
| 9 | Pilgrim ID & Luggage-Tag Rectifier | 2 | pass | Text legibility (ink IoU vs clean) 0.1338 -> 0.1479. | synthetic scene |
| 10 | Multi-Exposure HDR Fusion | 2 | pass | Clipped pixels 6.73% -> 0.17%. | synthetic scene |
| 11 | Build-Your-Own-ISP Demo | 2 | pass | ISP output vs source image: PSNR 28.86 dB, SSIM 0.9293. | synthetic scene |
| 12 | AR Museum & Campus Exhibit Guide | 2 | pass | Detected 100.0% of markers; pose recovered with solvePnP. | synthetic scene |
| 13 | Egyptian Crop Leaf-Disease Classifier | 3 | pass | [SMOKE TEST on synthetic data, not a result] classical features + kNN: 56.7% -> classical colour+LBP+HOG + linear head: 100.0% (delta +43.3%); data: synthetic stand-in (real dataset not found). | synthetic |
| 14 | Arabic OCR Character/Word Classifier | 3 | pass | [SMOKE TEST on synthetic data, not a result] Character accuracy 97.0%, word accuracy 93.5% (synthetic glyph alphabet (real AHCD not found)). | synthetic |
| 15 | Deepfake / Face-Swap Frame Detector | 3 | pass | [SMOKE TEST on synthetic data, not a result] classical features + kNN: 100.0% -> classical colour+LBP+HOG + linear head: 100.0% (delta +0.0%); data: synthetic stand-in (real dataset not found). Fake vs real: balanced accuracy 100.0%, ROC-AUC 1.000. | synthetic |
| 16 | Cairo Junction Vehicle Counter & Classifier | 3 | pass | [synthetic junction] counted 7 of 7; by class {'car': 1, 'bus': 2, 'truck': 2, 'motorcycle': 2}. | synthetic |
| 17 | Hajj/Umrah Crowd Density Estimator | 3 | pass | [synthetic crowd] MAE: baseline 12.02 -> hand-made 8.02 -> ridge on classical colour+LBP+HOG cell features 20.23 (mean true count 135.0); example scene caution (relative level, not a safety limit). | synthetic |
| 18 | Medical Imaging Screening Classifier | 3 | pass | [SMOKE TEST on synthetic data, not a result] Always-normal baseline 63.0% vs learned 85.2% on the same test set; balanced accuracy 80.0%, sensitivity 60.0%, specificity 100.0%. classical features + kNN: 77.8% -> classical colour+LBP+HOG + linear head: 85.2% (delta +7.4%); data: synthetic stand-in (real dataset not found). Research and educational use only; not a medical device and not validated for clinical screening or diagnosis. | synthetic |

## Robustness: with vs without the shared enhancement stage

Each cell is the mean over the seeded scenes. 'with' applies `cvkit.harsh.enhance`. A seed that finds nothing counts as a failure and is shown, never dropped. A negative result is reported as such.

### Project 1: Automatic Document & ID Scanner (scan ink IoU vs clean, higher is better)

| condition | without | with | change | helped |
|---|---|---|---|---|
| clean | 1.0 | 1.0 | 0.0 | no |
| harsh_sun | 0.9 | 0.888 | -0.012 | no |
| night | 0.58 | 0.851 | 0.271 | yes |
| shadow | 0.945 | 0.967 | 0.022 | yes |
| low_contrast | 0.932 | 0.956 | 0.024 | yes |

### Project 2: Ring-Road Lane & Vehicle-Edge Detector (lane detected %, higher is better)

| condition | without | with | change | helped |
|---|---|---|---|---|
| clean | 100.0 | 100.0 | 0.0 | no |
| harsh_sun | 100.0 | 100.0 | 0.0 | no |
| night | 97.9 | 100.0 | 2.1 | yes |
| shadow | 100.0 | 100.0 | 0.0 | no |
| low_contrast | 100.0 | 100.0 | 0.0 | no |

### Project 4: Egyptian Currency Coin Counter & Sorter (coin value error (EGP), lower is better)

| condition | without | with | change | helped |
|---|---|---|---|---|
| clean | 0.5 | 0.5 | 0.0 | no |
| harsh_sun | no result (2/2 failed) | no result (2/2 failed) | - | - |
| night | no result (2/2 failed) | no result (2/2 failed) | - | - |
| shadow | 4.75 | 4.75 | 0.0 | no |
| low_contrast | no result (2/2 failed) | no result (2/2 failed) | - | - |

### Project 5: Automated Bubble-Sheet Exam Grader (bubble reading accuracy %, higher is better)

| condition | without | with | change | helped |
|---|---|---|---|---|
| clean | 100.0 | 100.0 | 0.0 | no |
| harsh_sun | 100.0 | 100.0 | 0.0 | no |
| night | 0.0 | 100.0 | 100.0 | yes |
| shadow | 93.75 | 93.75 | 0.0 | no |
| low_contrast | 94.445 | 94.445 | 0.0 | no |

### Project 6: Sports Court Line Detector & Top-Down View (court corner error (px), lower is better)

| condition | without | with | change | helped |
|---|---|---|---|---|
| clean | 5.415 | 5.415 | 0.0 | no |
| harsh_sun | 5.44 | 5.44 | 0.0 | no |
| night | no result (2/2 failed) | no result (2/2 failed) | - | - |
| shadow | 261.095 | 267.815 | 6.72 | no |
| low_contrast | no result (2/2 failed) | no result (2/2 failed) | - | - |

### Project 7: Smart Parking Occupancy Counter (per-bay accuracy %, higher is better)

| condition | without | with | change | helped |
|---|---|---|---|---|
| clean | 98.96 | 98.96 | 0.0 | no |
| harsh_sun | 99.375 | 99.375 | 0.0 | no |
| night | 90.205 | 44.585 | -45.62 | no |
| shadow | 98.335 | 96.665 | -1.67 | no |
| low_contrast | 74.17 | 88.96 | 14.79 | yes |

### Project 8: Photogrammetric Fruit & Produce Sizer (size error %, lower is better)

| condition | without | with | change | helped |
|---|---|---|---|---|
| clean | 1.71 | 1.71 | 0.0 | no |
| harsh_sun | no result (2/2 failed) | no result (2/2 failed) | - | - |
| night | no result (2/2 failed) | no result (2/2 failed) | - | - |
| shadow | no result (2/2 failed) | no result (2/2 failed) | - | - |
| low_contrast | no result (2/2 failed) | no result (2/2 failed) | - | - |

### Project 9: Pilgrim ID & Luggage-Tag Rectifier (ID text ink IoU, higher is better)

| condition | without | with | change | helped |
|---|---|---|---|---|
| clean | 1.0 | 0.954 | -0.046 | no |
| harsh_sun | no result (2/2 failed) | no result (2/2 failed) | - | - |
| night | 0.236 | 0.448 | 0.212 | yes |
| shadow | 0.148 | 0.157 | 0.009 | yes |
| low_contrast | 0.132 | 0.175 | 0.043 | yes |

### Project 12: AR Museum & Campus Exhibit Guide (marker detection %, higher is better)

| condition | without | with | change | helped |
|---|---|---|---|---|
| clean | 100.0 | 100.0 | 0.0 | no |
| harsh_sun | 100.0 | 100.0 | 0.0 | no |
| night | 100.0 | 100.0 | 0.0 | no |
| shadow | 100.0 | 100.0 | 0.0 | no |
| low_contrast | 100.0 | 100.0 | 0.0 | no |

### Project 16: Cairo Junction Vehicle Counter & Classifier (vehicle class correct %, higher is better)

| condition | without | with | change | helped |
|---|---|---|---|---|
| clean | 96.45 | 89.3 | -7.15 | no |
| harsh_sun | 64.3 | 64.3 | 0.0 | no |
| night | 50.0 | 50.0 | 0.0 | no |
| shadow | 53.55 | 75.0 | 21.45 | yes |
| low_contrast | 75.0 | 67.85 | -7.15 | no |
