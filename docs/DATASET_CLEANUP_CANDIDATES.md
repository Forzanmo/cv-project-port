# Dataset cleanup candidates

Checked on 22 December 2026. **Nothing has been deleted.** All 14 files are the owner's downloads in the workspace folder
`C:\Users\Anmo2\Desktop\cv`, next to the repository. Deleting them needs the owner's approval.

| Group | Files | Bytes | Recommendation |
|---|---:|---:|---|
| Already extracted in `data/` | 7 | 1,386,383,010 | Safe to delete |
| Not used by any code | 5 | 3,982,747,276 | Delete unless you plan to use them |
| Keep | 2 | 44,357,321 | Their download page was not recorded, so they may not be replaceable |
| **All** | **14** | **5,413,487,607** | |

The repository's own data is 1,403,499,696 bytes, so everything together is 6,816,987,303 bytes against a budget of
2,000,000,000. Deleting only the already extracted files leaves 5,430,604,293, still over. Deleting both groups leaves
**1,447,857,017**, which is within budget. The BloodMNIST and ChestMNIST files can be downloaded again from MedMNIST.

## Already extracted in `data/`

| File | Bytes | Contents | Identical extracted copy? | Used? |
|---|---:|---|---|---|
| `plant32.npz` | 207,797,699 | PlantVillage at 32x32, 38 classes | Yes: byte-identical to `data/plant32.npz` | The copy in `data/` is used by project 13 |
| `pneumoniamnist.npz` | 4,170,669 | PneumoniaMNIST 28x28 | Yes: byte-identical to `data/pneumoniamnist.npz` | The copy is used by project 18 |
| `retinamnist.npz` | 3,291,041 | RetinaMNIST 28x28 | Yes: byte-identical to `data/retinamnist.npz` | The copy is used by project 18 |
| `archive (8).zip` | 25,159,080 | AHCD letters: CSV, PNG and MATLAB files, every file stored twice | Yes: all 16,805 distinct files are in `data/ahcd` | The copy is used by project 14 |
| `archive (9).zip` | 348,994,252 | ShanghaiTech crowd images and head positions, most files stored twice | Yes: all 2,395 distinct files are in `data/shanghaitech` | The copy is used by project 17 |
| `archive (10).zip` | 452,107,760 | Yonsei real and fake faces, every photo stored twice | Yes: all 2,041 distinct files are in `data/deepfake` | The copy is used by project 15 |
| `102flowers.tgz` | 344,862,509 | Oxford 102 Flowers, 8,189 photos | Yes: every photo is in `data/flowers102` | The copy is used by lab 11 |

## Not used by any code

| File | Bytes | Contents | Identical extracted copy? | Used? |
|---|---:|---|---|---|
| `bloodmnist_224.npz` | 1,540,731,655 | BloodMNIST 224x224, 17,092 images | No | No code reads it |
| `chestmnist_128.npz` | 1,426,132,371 | ChestMNIST 128x128, 112,120 images | No | No code reads it |
| `plantvillage_deeplearning_paper_dataset.7z` | 824,169,630 | Full-size PlantVillage leaves with train/test lists, 54,421 entries | No: `plant32.npz` holds small versions only | No code reads it; useful only to train project 13 on larger leaves |
| `bloodmnist_64.npz` | 156,251,765 | BloodMNIST 64x64, 17,092 images | No | No code reads it |
| `bloodmnist.npz` | 35,461,855 | BloodMNIST 28x28, 17,092 images | No | No code reads it |

## Keep

| File | Bytes | Contents | Identical extracted copy? | Used? |
|---|---:|---|---|---|
| `images.tar.gz` | 7,831,395 | 30 aerial car-park frames | Partly: `data/parking/images` was made from it, re-encoded | Source of project 7's data |
| `boxes.tar.gz` | 36,525,926 | The same 30 frames with bay outlines drawn on | No: only `annotations.json` was made from it | Source of project 7's labels |

## SHA-256

| File | SHA-256 |
|---|---|
| `plant32.npz` | `93b84fba1b954c3c61ac0630bdf34be3db23e9bff84bcd6b7105477c9716b6db` |
| `pneumoniamnist.npz` | `e1792d3f03751cb101e99f19a63b3c1941436c988665f47853417b05be250cd8` |
| `retinamnist.npz` | `254915f5f0a2074665c4676356824cf4ef4a3bcab233894b4bafcaf48962bd69` |
| `archive (8).zip` | `d658730d82932ed04db10f086ffffde635ac3c0decf3ee238251c4577d59640c` |
| `archive (9).zip` | `af5dc0978d676abc9f559540c24a903d18ab449206b970f0cc90f90e733146e3` |
| `archive (10).zip` | `213bd01e75a762d118bf05b93609c501c694057d20685201d5c19cd1d109eacb` |
| `102flowers.tgz` | `2d01ecc807db462958cfe3d92f57a8c252b4abd240eb955770201e45f783b246` |
| `bloodmnist_224.npz` | `534bfb674fcfcfecf691aaca942ced2181d3affae9528a645ae51d12e9f3e1a1` |
| `chestmnist_128.npz` | `aedd7edf293e5b56d3cb3ecb00abf8097a06522a38282351d54255ab7569a25f` |
| `plantvillage_deeplearning_paper_dataset.7z` | `d77991cc7711d705b7c2d5fdc34417752d92ff6bc8de98b42dbeed8583db3739` |
| `bloodmnist_64.npz` | `4865e31d7fc4142e6f9a49c52b407b512dbe202e4ab7dd3915f824988e6cb0e6` |
| `bloodmnist.npz` | `062023e186f537e26b3c21ea3b2614ddfc475e8a14825dfd20663bbb7e37bddc` |
| `images.tar.gz` | `921b00553251c8cdee98328bc6e3237b4a6a176f347dab1aa4b6892d7bf239d7` |
| `boxes.tar.gz` | `bd73804d21d98097b3f5f791e7fdd016c39755fdf6a2e489084e3fe33fffb655` |

## How this was checked

- `.npz` copies: SHA-256 of the whole file on both sides.
- Archives: the CRC-32 and size of every file inside, compared with every file in the matching `data/` folder.
- `images.tar.gz`: none of its 30 PNGs is byte-identical to `data/parking/images`, because the import step re-encodes them.
- Use: a search of the repository's Python and workflow files for each dataset name.
