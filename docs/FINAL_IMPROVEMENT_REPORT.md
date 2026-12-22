# Final improvement report (22 December 2026)

> **Closure update, same day.** Pull request #4 is merged (`4f2dbd1`). The current estimate, 84.5/100, and the release gates are in
> [`FINAL_SUBMISSION_AUDIT.md`](FINAL_SUBMISSION_AUDIT.md); sections C, E and F below describe the state before it. New results,
> both from [run 51128113878](https://github.com/Forzanmo/cv-project-port/actions/runs/51128113878):
>
> | Project | Result | Meaning |
> |---|---|---|
> | 14 | **0.1%** word accuracy on 1,000 real handwritten words; 48.6% on the same words composed from separate letters | The reader cannot read joined writing. Section B's word scores are for composed words only |
> | 16 | Count error on 40 unused synthetic scenes: 62 project pipeline, 61 comparison tracker, **43** chosen by scene | `tracking.count_video` chooses by scene; on the junction the project pipeline is still best (18 against 20) |
> | 16 | Independent public clip, 2 cars and 1 pedestrian crossing: project pipeline 7, chosen by scene 4 | Better, but pedestrians are counted too |

Branch `final-improvement-sprint`, started from `8f464b8`. Every before and after number is generated from the committed
result files into [`FINAL_EXPERIMENT_COMPARISON.json`](../reports/FINAL_EXPERIMENT_COMPARISON.json).

## A. Executive summary

- **Project 14 (Arabic OCR):** a mismatch between training and reading was found and fixed. Word accuracy on the same 200
  composed words rose from 20.0% to 47.5%.
- **Project 18 (medical):** a head tuned on training images only catches 90.7% of abnormal cases (was 53.6%), and gives up
  specificity for it (65.1%, was 79.0%).
- **Project 15 (deepfake):** a quarter of the fakes can be spotted from their JPEG settings. With that controlled, balanced
  accuracy is 60.0% (was 55.1%). It is still a weak detector.
- **Project 16 (vehicle counter):** the cause of the over-count was identified. A comparison tracker counts 7 against 4 true
  on the public clip (the project pipeline counts 12). It is worse on the synthetic junction, so it is not the default.
- **Readiness: 83.5/100, not 95.** What holds the score down is evidence only the owner can collect.

## B. Before and after

| Project | Measure | Before | After | Change | Test set |
|---|---|---:|---:|---:|---|
| 14 | word accuracy, random strings | 20.0% | 47.5% | +27.5 | 200 composed words, AHCD letters |
| 14 | letters read inside words | 61.8% | 76.3% | +14.5 | same |
| 14 | word accuracy, real spellings | 21.5% | 49.5% | +28.0 | 200 composed words |
| 14 | the same with a closed 2000-word lexicon | 75.0% | 83.5% | +8.5 | same; every test word is in the lexicon |
| 14 | isolated-letter accuracy | 87.1% | 87.1% | 0 | 560 letters |
| 18 | sensitivity | 53.6% | 90.7% | +37.1 | 306 RetinaMNIST images |
| 18 | specificity | 79.0% | 65.1% | **-13.9** | same |
| 18 | balanced accuracy | 66.3% | 77.9% | +11.6 | same |
| 15 | balanced accuracy | 55.1% | 60.0% | +4.9 | 588 Yonsei photos |
| 15 | ROC-AUC | 0.560 | 0.642 | +0.082 | same |
| 16 | vehicles counted (4 true), comparison tracker | 12 | 7 | error 8 to 3 | one public clip |
| 13 | accuracy | 85.3% | 85.3% | 0 | 1,140 PlantVillage images |
| 17 | count MAE | 30.76 | 30.76 | 0 | 40 ShanghaiTech B scenes |

Projects 13, 14, 17 and 18 were measured on
[GitHub Actions run 51115954553](https://github.com/Forzanmo/cv-project-port/actions/runs/51115954553) at `d621365`.
Projects 15 and 16 were measured locally on CPU, because their data is not available to a runner.

**Project 14.** The classifier trained on letters trimmed to their ink, but letters cut from a word kept a loose border and
looked smaller. They are now trimmed the same way. Character error rate is 0.238 and word error rate 0.525. *Limits:* words
are composed from isolated letters; accuracy on real connected handwriting was measured afterwards and is 0.1%.

**Project 18.** Penalty and threshold come from five-fold cross-validation on the training images; a test checks that the test
labels cannot influence them. ROC-AUC 0.804, PR-AUC 0.593, Brier score 0.178. Caught by grade 1 to 4: 73.3%, 83.3%, 100%,
100%. On RetinaMNIST's official 400-image test split: balanced accuracy 79.0%, sensitivity 86.7%, specificity 71.3%.
*Limits:* 28x28 images, 14 and 15 test images in two grades, patient overlap between splits unchecked. Research and
educational use only.

**Project 15** ([`P15_ARTEFACTS.json`](../reports/P15_ARTEFACTS.json)). Every real photo uses one JPEG quantization table; 240 of
960 fakes use others. DCT, residual, spectrum, LBP and colour features from raw files scored a cross-validated ROC-AUC of
0.680, but 0.582 against fakes saved like the real photos. After identical re-encoding they added nothing to MobileNetV3. The
arm chosen on training data (MobileNetV3 on four full-resolution tiles) was scored once on test: balanced accuracy 95%
interval 55.7% to 63.9%, fake recall easy 0.53, mid 0.63, hard 0.68. *Limits:* its head is fitted on training plus validation
images while the earlier head used training images only, so part of the gain may come from more data. These are edited
photographs, not video face swaps.

**Project 16** ([selection](../reports/P16_TRACKER_SELECTION.json), [clip](../reports/P16_PUBLIC_CLIP_TRACKERS.json)). On 20
held-out seeds per scene type the total count error went from 51 to 21 on overhead scenes with long vehicles, and from 19 to
38 on the junction. The clip was counted again after the code moved to `cvkit/tracking.py`, by
`scripts/p16_public_trackers.py`, with the same result. *Limits:* one clip with four cars, studied before the tracker was designed, so not a blind test; no
labelled real crops, so no real class accuracy.

**Not finished.** Three local runs were stopped before they completed: a second project 16 selection round, project 14 on
AHCD's separate-writer test file, and the rerun needed to make the new tracker project 16's default. None is counted as a
result. No real handwritten-word dataset was downloaded (section C). Projects 1-12 were not changed or rescored beyond CI.

## C. Dataset inventory

| | Bytes |
|---|---:|
| Repository-managed at the start | 1,276,311,304 |
| Downloaded to this machine | 0 |
| Peak during the sprint, with feature caches | 1,390,668,798 |
| Repository-managed at the end | 1,321,802,550 |
| Remaining allowance under 2,000,000,000 | 678,197,450 |
| Owner's loose archives next to the repository, not touched | 5,413,487,607 |

The repository is within budget. Total storage on the machine is not, because of the loose archives, so nothing was
downloaded. Details: [`DATASET_BUDGET_REPORT.md`](DATASET_BUDGET_REPORT.md).

## D. Software verification

[GitHub Actions run 51118673026](https://github.com/Forzanmo/cv-project-port/actions/runs/51118673026) on `dcd39e9`: success.
Pull request #4 shows the checks of later commits.

| Check | Result |
|---|---|
| Tests collected / passed / failed / skipped | 226 / 224 / 0 / 2 (counted from the progress output; the skips need data that is not committed) |
| `python -m reports.benchmark 2` (18 projects, synthetic) | finished |
| `python -m labs.run_all` (eight classical labs) | finished |
| `scripts/check_claims.py` | 33 claims, 0 mismatches; 9 of them can only be reproduced locally |
| `scripts/check_links.py` | 0 broken links |
| `scripts/scan_secrets.py` | 230 files, 0 findings |
| Demo app start | HTTP 200 |
| Verify ML environment, Verify static browser demo | success |

The full suite was not run locally; only the tests for changed code were. The first CI run on this branch
([51115954352](https://github.com/Forzanmo/cv-project-port/actions/runs/51115954352)) failed one test, which caught project 16's
source changing without its committed measurement; that file was restored. All workflows now use v7 actions on Node 24.

Commits: `66c7223` project 14, `2008db3` projects 15 and 18, `1458957` and `122c1f4` project 16, `564ec33` budget check,
`d621365` CI, `65a8acd` real-data rerun, `dcd39e9` documentation.

## E. Academic assessment

A self-assessment against the rubric, not a grade. The brief for this sprint quotes 83/100 as the starting point; the last
itemised score in the repository is 80, from before the online demo went live.

| Category | Weight | Score | Why points are missing |
|---|---:|---:|---|
| Four portfolio milestones | 20 | 17 | No calibration of the owner's own phone and no RAW/JPEG pair; one repository instead of four awaits the TA |
| Eighteen pipelines | 25 | 22.5 | Projects 12, 14, 15 and 16 are Partly met; stretch goals open for 11, 13, 16 and 17 |
| Dataset and real-world validation | 15 | 6.5 | No self-captured data for projects 1-12 and 16; no real handwriting; no junction clip |
| Experimental correctness | 15 | 14.5 | The project 16 clip is not a blind test |
| README and documentation | 10 | 9.5 | The README is long for a 30-second read |
| Testing and CI | 10 | 9.5 | Projects 7, 15 and 16 cannot be measured on real data in CI |
| Accessibility and delivery | 5 | 4 | Demo is live and the release is tagged; the instructor has no recorded access |
| **Total** | **100** | **83.5** | |

The model gains move the total little, because the rubric's largest gap is real data the owner has to collect.

## F. Remaining work

| Priority | Problem | Why it is open | Action | Effort | Who |
|---|---|---|---|---|---|
| 1 | No self-captured data for projects 1-12 and 16 | Needs a camera | Follow [`CAPTURE_CHECKLISTS.md`](CAPTURE_CHECKLISTS.md), then `python scripts/captures.py run` | 1-2 days | Owner |
| 2 | No phone calibration or RAW/JPEG pair | Needs the phone and a printed board | `scripts/calibrate_camera.py`; `data/captures/p11_isp/` | 2-3 hours | Owner |
| 3 | Monorepo, and instructor access | Not a code decision | Ask the TA; add them as collaborators | minutes | Owner, instructor |
| 4 | OCR on real handwritten words | No such data here; total storage is over 2 GB | Review the loose archives, then add a small AHAWP subset split by writer | half a day | Owner decision, then code |
| 5 | The new tracker is not project 16's default | Reruns were stopped | Wire in `cvkit/tracking.py`, then run `scripts/vehicle_seeds.py --label after` and `scripts/public_footage.py` | 1 hour | Code |
| 6 | Real vehicle classes unmeasured | No labelled crops | Label a few hundred crops and pass `crops_dir=` | half a day | Owner |

## G. GitHub handoff

- Branch: https://github.com/Forzanmo/cv-project-port/tree/final-improvement-sprint
- Draft pull request: https://github.com/Forzanmo/cv-project-port/pull/4 (merged as `4f2dbd1`; `v1.0.0-submission` untouched; repository still private)
- Updated: [README](../README.md), [compliance](COMPLIANCE.md), [dataset register](DATASET_REGISTER.md),
  [traceability](SUBMISSION_TRACEABILITY.csv), [checklist](SUBMISSION_CHECKLIST.md), [remaining actions](REMAINING_ACTIONS.md)
