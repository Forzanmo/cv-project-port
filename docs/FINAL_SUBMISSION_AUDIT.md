# Final submission audit (17 December 2026)

> Historical record. The current assessment is in [`FINAL_IMPROVEMENT_REPORT.md`](FINAL_IMPROVEMENT_REPORT.md) (22 December 2026).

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
