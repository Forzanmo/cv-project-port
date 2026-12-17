# Final submission audit (17 December 2026)

Branch `readme-submission-fixes`. Checked against the CSE381 Student Portfolio & GitHub Guide and the Capstone &
Portfolio Project Catalog. Every status below points at evidence in the repo; the requirement-by-requirement list is
[`SUBMISSION_TRACEABILITY.csv`](SUBMISSION_TRACEABILITY.csv), and the clean-clone command log is
[`reports/FINAL_VERIFICATION.md`](../reports/FINAL_VERIFICATION.md).

**Verdict: NOT READY for final submission.** The code, tests, documentation and tooling are in submission shape; the
gaps are evidence only the owner can produce (self-captured data, a real-data re-run, personal reflections) and
decisions only the owner or the TA can make (monorepo, publishing, merging).

## Readiness score

Weights are the ones set for this audit. A component scores full marks only with evidence.

| Component | Weight | Score | Why not full |
|---|---|---|---|
| Four milestones | 20 | 15.5 | Milestone 2 has no real phone calibration or RAW pair; Milestone 3's labs 10-11 are carried forward and the online demo is not live; monorepo awaits TA confirmation |
| 18 project pipelines | 25 | 22 | Pipelines: 14 Met, 4 Partly (12, 14, 15, 16). Stretch goals: 14 Met, 3 Partly (11, 16, 17), 1 Not met (13, hosted demo) |
| Dataset and real-world validation | 15 | 4 | 5 projects on real public datasets, results partly stale; 0 of 13 self-captured sets collected |
| Experimental correctness | 15 | 12 | Bugs fixed and covered by tests (below); project 15 and 18 entries in `REAL_DATA_RESULTS.md` are stale until re-run |
| README and documentation | 10 | 8 | Five reflections pending owner review |
| Testing and CI | 10 | 9 | 69 tests and 11 clean-clone steps pass at `67d5b4e`, CI green there; CI on the merge into `main` has not run yet |
| Accessibility and delivery | 5 | 2 | Online demo prepared, not published; repository private |
| **Total** | **100** | **72.5** | |

The earlier 82% estimate (first review, same day) used a looser, unweighted reading. This score is lower because the
weighted rubric gives real-world data 15 points and that is where the largest gap is; nothing that worked before was
broken.

## What changed on this branch

- **Bugs fixed, each with a regression test:** RGGB demosaic swapped red and blue (ISP PSNR 17.8 to 28.9 dB); produce
  sizer accepted any rectangle as the ID card and reported errors up to 8000% under bad light (now validates the
  card's aspect and shape, measures through the card homography, and refuses with a reason); vehicle counter ignored
  real video input; medical baseline compared against the pool instead of the test set; deepfake tiers mislabelled.
- **New capability asked for by the briefs:** leaf-disease model save/load and single-image inference with class
  names; real RAW input for the ISP; calibration input for the produce sizer; real video and real crops for the
  vehicle counter.
- **Evidence tooling:** results manifest plus claim checker, dataset register, capture checklists and a capture
  checker/runner, secret scanner, link checker, end-to-end MCP and app tests, provenance in real-data results,
  Tesseract OCR evidence.
- **CI:** secret scan, link check, claim check and app-start check added; concurrency fixed.
- **Hygiene:** assets losslessly optimised (23.9 MB to 20.6 MB), no secrets in tracked files or history.

## Not done, and why

| Item | Reason |
|---|---|
| Real-data re-run at the final commit | Dataset hosts are unreachable from the verification machine and torch is not installed there |
| Self-captured data | Needs the owner's camera |
| Reflections | Must be the owner's own words |
| Online demo, merge to `main`, release tag, visibility | Need the owner's authorization (and an `HF_TOKEN` secret for the demo) |
| Lab 5-9 topics | Two are not named in the guide; the syllabus decides |

Owner steps: [`REMAINING_ACTIONS.md`](REMAINING_ACTIONS.md). Checklist: [`SUBMISSION_CHECKLIST.md`](SUBMISSION_CHECKLIST.md).
