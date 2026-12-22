# Final submission audit (22 December 2026)

**Verdict: not ready for final submission. Verified score: 84/100.** The software is finished to a submission standard. What
is missing is mostly evidence that only the owner can collect. No new release tag was made, because the gates below are not
all met; `v1.0.0-submission` is unchanged. This is a self-assessment against the rubric, not a grade.

## Score

| Category | Weight | Verified | Technical work could add | Owner could add | Instructor must confirm |
|---|---:|---:|---:|---:|---:|
| Four portfolio milestones | 20 | 17 | 0 | 2 | 1 |
| Eighteen pipelines | 25 | 22.5 | 1.5 | 1 | 0 |
| Dataset and real-world validation | 15 | 7 | 0.5 | 7.5 | 0 |
| Experimental correctness | 15 | 14.5 | 0 | 0.5 | 0 |
| README and documentation | 10 | 9.5 | 0.5 | 0 | 0 |
| Testing and CI | 10 | 9.5 | 0 | 0.5 | 0 |
| Accessibility and delivery | 5 | 4 | 0 | 0.5 | 0.5 |
| **Total** | **100** | **84** | **2.5** | **12** | **1.5** |

It was 83.5. The half point is for real-world validation: project 14 now has a real handwriting result and project 16 an
independent public clip. The handwriting result is poor (0.1%); the credit is for measuring it, not for the score it got.

| Missing points | Reason |
|---|---|
| Milestones, 3 | No calibration of the owner's phone and no RAW/JPEG pair (2). One repository instead of four is not confirmed (1) |
| Pipelines, 2.5 | Project 14 cannot read joined writing, project 15 is weak, project 13's diagnosis demo is not hosted (1.5). Projects 12 and 16 have no real markers or junction (1) |
| Data, 8 | No self-captured data for projects 1 to 12 and 16 (7.5). Project 14's handwriting is evaluated but not trained on (0.5) |
| Correctness, 0.5 | No blind test of the vehicle counter on a real junction |
| Documentation, 0.5 | The README is long for a 30-second read |
| Testing, 0.5 | Project 15 cannot be repeated on a runner without the owner's Kaggle key |
| Delivery, 1 | The instructor has no recorded access |

## Release gates

| Gate | State | Evidence |
|---|---|---|
| All 18 pipelines run | Pass | `python -m reports.benchmark 2` in [run 51139591601](https://github.com/Forzanmo/cv-project-port/actions/runs/51139591601) on `9a6e2ea`. Its code is identical to the merged `main`, where only the two regenerated reports (`LABS.md`, `SCOREBOARD.md`) differ |
| Tests | Pass: 231 passed, 2 skipped, 0 failed | Same run. The skips need data that is not committed (projects 7 and 15) |
| Claims, links, secrets | Pass | Same run |
| Pull request #4 reviewed and merged | Pass, with a caveat | Merge commit `4f2dbd1`; all five checks green on `97a9fc1`. The reviewer was the same assistant that wrote the change, so it was not an independent review |
| Online demo | Pass | Redeployed on 22 December 2026 and tested in a real browser: https://static-publish.vercel.app shows 18 cards, the ISP sliders change the image, filters and phone layout work, and the flower model named 4 of 5 validation photos correctly. It runs the ISP and flower demo, not all 18 projects |
| Dataset storage in the repository | Pass | 1,403,499,696 of 2,000,000,000 bytes ([report](DATASET_BUDGET_REPORT.md)) |
| Dataset storage on the whole machine | **Fail** | 6,816,987,303 bytes with the owner's loose archives ([cleanup register](DATASET_CLEANUP_CANDIDATES.md)) |
| Self-captured evidence | **Fail** | [Owner checklist](OWNER_CAPTURE_CHECKLIST.md) |
| TA answers | **Open** | No confirmation is documented anywhere in the repository |
| Instructor access | **Open** | The repository is private and its only collaborator is the owner. Steps: [owner setup guide](OWNER_SETUP_GUIDE.md#give-the-instructor-access) |
| Pull request #5 reviewed and merged | Pass, with a caveat | Merge commit `4c00650`; all seven GitHub Actions checks green on `9a6e2ea`. Graphify, an external automated reviewer, reviewed the commit before it; the fixes were merged before its second look, which it then skipped. No person has reviewed it |

## Review of pull request #4

| Finding | Severity | Outcome |
|---|---|---|
| The project 16 clip count was copied from console output made before the tracker code moved | Medium | Recounted by `scripts/p16_public_trackers.py`: 7 and 12 again |
| The head commit had no CI run | Medium | A new head commit was pushed and all checks passed before merging |
| Project 15's new head trains on training plus validation images, the old one on training only | Low | Disclosed in the improvement report |
| `scripts/check_claims.py` crashed on Windows once a README held Arabic text | Low | Fixed after the merge |
| The README said the TA had accepted synthetic calibration, with nothing to document it | Medium, older than the pull request | Reworded |
| `scripts/captures.py` never passed the owner's calibration to projects 7, 8 and 12 | Medium, older than the pull request | Fixed, with a test |

No data leakage was found: penalties, thresholds and tracker settings come from training images or tuning seeds only.

## Review of pull request #5

Graphify, an automated reviewer, first rated it "fix before merging" and raised 10 points. No person has reviewed it.

| Point | Outcome |
|---|---|
| The handwriting workflow said its downloads were pinned and checked, but the AHCD zip was not | Fixed: fixed revision and SHA-256. Its four files are byte-identical to the ones used, so the result stands |
| An unreadable calibration file stopped the whole capture run | Fixed, with a test |
| A failed `git` call left the recorded commit blank; a missing report did not fail the workflow; dependency changes did not rerun it | Fixed |
| `calibrate_camera.py` reported the wrong name when `--out` had no `.npz` | Fixed, with a test |
| The threshold comment described the tie-break wrongly | Comment fixed. The tied values were 0.45, 0.50 and 0.55, so the threshold does not change |
| The closed vocabulary contains the correct word | Intended: that is what closed vocabulary means, and it is never reported as open reading accuracy |
| Public clips have no error column | The report gives each count next to the hand count (7 of 4, and 4 of 2) |
| Automatic mode subtracts the background twice | Accepted: the two trackers need different settings, and it only costs time |

## Repeat checks on the learned projects

Projects 14 and 16 were evaluated again on a GitHub runner in [run 51139573735](https://github.com/Forzanmo/cv-project-port/actions/runs/51139573735). Project 16's counts were
identical. Project 14's real handwriting stayed at 0.1% word accuracy; its words composed from separate letters gave 48.3%
against the published 48.6%, a normal difference between machines.

- **Project 15:** the JPEG-control experiment was repeated from cached features. Balanced accuracy 60.0% and ROC-AUC 0.642 came
  out the same, and no figure moved by more than 0.0007. Against fakes saved with the real photos' JPEG table it scores 61.0%
  and 0.652, so the result does not come from that shortcut. It remains a weak detector.
- **Project 18:** the official 400-image RetinaMNIST test split was repeated and matched to every recorded digit: sensitivity
  86.7%, specificity 71.3%, balanced accuracy 79.0%. On this project's own split, sensitivity is 90.7% and specificity 65.1%:
  more cases caught, more healthy eyes flagged. It is an educational prototype, not a validated medical system.
- **Projects 13 and 17:** unchanged at 85.3% accuracy and a count error of 30.76. Not retrained.

# Earlier audit (17 December 2026)

> Historical record, kept unchanged.

Branch `readme-submission-fixes`. Checked against the CSE381 Student Portfolio & GitHub Guide and the Capstone &
Portfolio Project Catalog. Every status below points at evidence in the repo; the requirement-by-requirement list is
[`SUBMISSION_TRACEABILITY.csv`](SUBMISSION_TRACEABILITY.csv), and the clean-clone command log is
[`reports/FINAL_VERIFICATION.md`](../reports/FINAL_VERIFICATION.md).

**Verdict: NOT READY for final submission.** The code, tests, documentation and tooling are in submission shape,
and the real-data results now have a verified rerun. The gaps are evidence only the owner can produce (self-captured
data, own phone calibration, Kaggle access for project 15) and decisions only the owner or the
TA can make (monorepo, publishing, merging, access).

## Readiness score (recalculated after the 17 December rerun and the lab 12b reproducibility work)

Weights are the ones set for this audit. A component scores full marks only with evidence. Score history: 72.5, 76, 76.5, 78, now 80 (the owner's reflections were added on 21 December 2026). The browser demo went live at https://static-publish.vercel.app on 21 December 2026; the demo deductions below predate that and are not rescored here.

| Component | Weight | Score | Deductions, each with its reason |
|---|---|---|---|
| Four milestones | 20 | 16 | −2: Milestone 2 has no calibration of the owner's own phone and no real RAW pair. −1: Milestone 3's online demo is prepared but not published. −1: the monorepo layout awaits the TA's answer. (Labs 10-11 are no longer carried forward: +0.5) |
| 18 project pipelines | 25 | 22 | −2: four pipelines only Partly met (12, 14, 15, 16). −1: stretch goals Partly met for 11, 16 and 17 and not met for 13 (hosted demo). Unchanged: no pipeline code changed in this pass |
| Dataset and real-world validation | 15 | 5.5 | −9: none of the 13 self-captured data sets exists. −0.5: project 16 is now the only project with no real data at all, and no real junction clip exists. Six real-data projects (7, 13, 14, 15, 17, 18) and labs 10-11 have a provenance-recorded run (+1): projects 7 and 15 joined, so no project rests on an unreproduced run any more |
| Experimental correctness | 15 | 15 | No deduction left. Project 15's numbers now come from a provenanced rerun and its per-difficulty breakdown scores the fake class, verified against the dataset's own tier counts (+1). Project 18 compares against the right baseline on a 306-image test set (+1.5). Lab 12b's nondeterminism is measured and bounded rather than unquantified (+0.5). All three are held by tests |
| README and documentation | 10 | 10 | No deduction left: all five "What I learned" sections open with the owner's own words |
| Testing and CI | 10 | 9.5 | −0.5: CI has not run on the merge into `main`, and the torch labs and real-data results run only on request, not on every push |
| Accessibility and delivery | 5 | 2 | −2: online demo not published. −1: repository private and not yet shared with the instructor; not merged or tagged |
| **Total** | **100** | **80** | |

### The lab 12b reproducibility finding is closed

The earlier −0.5 said "lab 12b's KNN subtractor is not bit-reproducible run to run". That is still literally
true and always will be: the variation lives inside OpenCV's KNN sample bookkeeping, it survives
`cv2.setNumThreads(1)` (which widened the spread rather than removing it), and it cannot be seeded from the lab.
What the deduction was really charging for is a published figure whose variability was unknown. That is fixed at
`4e5f854`:

- Every method is now run five times and the report carries a repeatability block per method: min, max, spread,
  standard deviation, how many distinct values appeared, whether it is bit-reproducible, and each run's value.
- The headline IoU is the **mean** of those runs, never the best of them.
- The lab publishes `IOU_TOLERANCE = 0.02` as the band a comparison against its figures should allow.

Measured spread, Ubuntu CI and Windows local, five runs on a fixed seed: mog2, frame_diff and running_average
0.000000 (bit-identical); KNN 0.000635. The widest spread ever recorded for this lab is 0.0015, with threads
pinned, and `reports/FINAL_VERIFICATION.md` independently noted 0.7645 against 0.7638 at `67d5b4e`, a spread of
0.0007. Every one of those is at least an order of magnitude inside the 0.02 tolerance, and none of them moves a
ranking or a README claim: KNN's mean is 0.7644, so the 0.764 in `README.md` and `RESULTS_MANIFEST.json` stands.
The measured variability therefore satisfies the justified tolerance, and the deduction is withdrawn. Two tests
keep it closed: one asserts the repeatability block is present, complete and inside the published tolerance, the
other that the headline equals the mean of the per-run values and not `max()` over them.

### Project 15 is reconciled with its rerun

The audit used to say project 15 rested on an earlier run with no provenance and a mislabelled per-difficulty
breakdown. It was reproduced at `d5924f6` with full provenance, but nothing downstream had been updated: the README
still showed the old 54.4%/53.6% marked "not reproduced", and both manifest claims still pointed at
`reports/REAL_DATA_RESULTS_EARLIER.md`. That is now fixed, and the difficulty labels were verified rather than taken
on trust:

- The fake class is named by tier in the filenames. Counted off the distributed folders: easy 240, mid 480, hard 240,
  960 in all. No file falls outside those three, so nothing lands in the "unknown" bucket the code keeps for renamed
  files.
- The breakdown scores `preds == fake_class` on fake-labelled images, which is fake recall. Weighting the reported
  per-tier recalls by those tier shares gives 0.5215 against a reported fake sensitivity of 0.5186 -- the agreement a
  correctly-scored breakdown has, and not what scoring the other class would give.
- The tiers do not order the way their names suggest: easy 0.50, mid 0.47, hard 0.65. The README says so, because it
  is evidence the features are not reading swap artefacts at all.

The claim status is `verified_local`, not `verified`: the Yonsei set is Kaggle-only and project 7's car parks are
imported by hand, so the numbers are current and provenanced but no GitHub runner can repeat them. `check_claims.py`
reports that apart from stale claims. All 18 claims are current and none is unreproduced.

### A missing dataset used to delete a committed result

Triggering the real-data workflow for the lab report exposed a worse bug than the one being chased. Run 50133138382
ran on a CPU runner with no Kaggle key and no imported car parks, and rewrote both results files without projects 7
and 15 -- 569 lines deleted, a GPU provenance block replaced by a CPU one, and two projects made to look as though
they had never run. The script listed both in `not_found` and dropped them anyway.

`scripts/real_data_results.py` now reads the committed file before writing and carries forward any project it could
not measure, tagged with the commit, runner, device and dataset hash of the run that produced it, so a carried result
can never be read as part of the current run. The report states which projects were measured and which were carried.
Regenerating on the machine that has every dataset returned all six projects bit-identical to `d5924f6`, field for
field, with identical dataset hashes: nothing in those numbers drifted.

### Why the score moved

The score rose because evidence improved, not because the rubric was relaxed: the real-data numbers and labs 10-11
were rerun from public sources on a GitHub Actions runner, with the commit, backbone and dataset hashes recorded, and
the whole branch passed a fresh-clone run and CI at `fadaf64`. Project 18's new result is less flattering than the
old one (70.9%, below its own classical baseline), and the README says so.

## What changed on this branch

- **Bugs fixed, each with a regression test:** RGGB demosaic swapped red and blue (ISP PSNR 17.8 to 28.9 dB); produce
  sizer accepted any rectangle as the ID card and reported errors up to 8000% under bad light (now validates the
  card's aspect and shape, measures through the card homography, and refuses with a reason); vehicle counter ignored
  real video input; medical baseline compared against the pool instead of the test set; deepfake tiers mislabelled.
- **New capability asked for by the briefs:** leaf-disease model save/load and single-image inference with class
  names; real RAW input for the ISP; calibration input for the produce sizer; real video and real crops for the
  vehicle counter.
- **Evidence that cannot delete itself:** a real-data run that cannot reach a dataset now carries that project's
  committed result forward with its original provenance instead of dropping it, and the results file says which
  projects it measured and which it carried.
- **Reproducibility measured:** lab 12b scores every background subtractor five times and publishes the spread,
  the standard deviation and each run's value, with the headline set to the mean rather than the best run and a
  justified tolerance (0.02) for comparisons against it.
- **Evidence tooling:** results manifest plus claim checker, dataset register, capture checklists and a capture
  checker/runner, secret scanner, link checker, end-to-end MCP and app tests, provenance in real-data results,
  Tesseract OCR evidence.
- **CI:** secret scan, link check, claim check and app-start check added; concurrency fixed.
- **Hygiene:** assets losslessly optimised (23.9 MB to 20.6 MB), no secrets in tracked files or history.

## Not done, and why

| Item | Reason |
|---|---|
| Project 15 rerun **in CI** | Done locally at `d5924f6` with provenance, and again on 19 December 2026 at `522fe3e` on CPU (frozen backbone 55.1%, was 54.9%), and reconciled with the README and the manifest. Still not repeatable on a runner: the Yonsei dataset is only on Kaggle and needs the owner's Kaggle key as a repository secret. Unofficial mirrors were not used because their provenance is unknown |
| Project 16 on real data | No real junction clip or labelled crops exist yet |
| Self-captured data | Needs the owner's camera |
| Online demo, merge to `main`, release tag, visibility | Need the owner's authorization (and an `HF_TOKEN` secret for the demo) |
| Lab 5-9 topics | Two are not named in the guide; the syllabus decides |

Owner steps: [`REMAINING_ACTIONS.md`](REMAINING_ACTIONS.md). Checklist: [`SUBMISSION_CHECKLIST.md`](SUBMISSION_CHECKLIST.md).
