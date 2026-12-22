# Session handoff, 17 December 2026 (evening)

Where to pick up tomorrow. Branch `readme-submission-fixes`, pull request #3, still a **draft**: not merged,
not published, not tagged. Last commit pushed: `bf14762`.

The long-lived handoff is [`HANDOFF.md`](HANDOFF.md); the owner-only list is [`REMAINING_ACTIONS.md`](../REMAINING_ACTIONS.md).
This file is only about this session and what it left mid-flight.

## Start here

```powershell
Set-ExecutionPolicy -Scope Process -ExecutionPolicy RemoteSigned
& .\.venv\Scripts\Activate.ps1
git pull --rebase origin readme-submission-fixes        # the network drops often; retry it
python -m pytest -q                                    # expect 109 passed
python scripts/check_claims.py                         # expect 18 claims, 0 mismatches, 0 stale
```

## Done this session

| Commit | What |
|---|---|
| `4e5f854` | Lab 12b measures its own run-to-run variability: five runs per method, headline is their **mean**, repeatability block per method, `IOU_TOLERANCE = 0.02` |
| `000f0e5` | Asked the real-data workflow for a with-labs rerun, to regenerate `reports/LABS.md` on Ubuntu with torch |
| `762b0e8` | Project 15 reconciled with its rerun; new `verified_local` claim status; `real_data_results.py` carries a missing project forward instead of deleting it; `tests/test_real_data_integrity.py` (13 tests) |
| `8c9e288` | Projects 7 and 15 restored to the real-data results, measured not carried |
| `bf14762` | Audit, traceability matrix and checklist updated; readiness **76 -> 78** |

Two findings closed, both on evidence rather than assertion:

- **Lab 12b reproducibility.** KNN is still not bit-reproducible and never will be -- the variation is inside
  OpenCV's sample bookkeeping and `cv2.setNumThreads(1)` *widened* it. It is closed because the variability is now
  measured and bounded: spread 0.000635 over five runs, the same figure on Ubuntu CI and Windows local, against a
  worst-ever 0.0015 and a published tolerance of 0.02. KNN's mean is 0.7644, so the README's 0.764 stands.
- **Project 15.** Was already rerun at `d5924f6` but nothing downstream knew. Difficulty labels verified against the
  distributed folders (easy 240 / mid 480 / hard 240, nothing outside them); tier-weighted recall 0.5215 against a
  reported fake sensitivity of 0.5186, so the breakdown scores the fake class, which is what the old run got wrong.

## Open, in priority order

1. **`reports/LABS.md` still lacks the lab 12b variability evidence.** This is the one task from the session's brief
   that is not finished. The file must come from a run that includes labs 10 and 11, or those two get marked
   "carried forward" and the audit loses evidence it currently has. `run-all` has no torch, so it cannot be that run.
   The route is the real-data workflow with `with-labs` in `.github/real-data-request.txt` (already set). **It has
   failed twice**, both times at a commit step, and the second failure is the good kind -- see below. Next attempt:
   re-run workflow "Real-data rerun" from the Actions tab once the branch is settled, and watch the
   *Commit lab results* step specifically.
2. **A concurrent session is editing this branch.** Commit `f97fd5a`, "Real-data workflow: set aside regenerated lab
   panels before pulling", was authored at 19:42 by another Claude session (co-author trailer: Opus 5.5), not by this
   one. Check with whoever ran it before pushing, or you will both rebase over each other. That commit is a real fix:
   the lab runner leaves every panel dirty, which made the workflow's `git pull --rebase` refuse.
3. **Engineering gaps named in the audit but not touched** (none of them owner-gated):
   - Testing and CI, -0.5: the torch labs and real-data results run only on request. A schedule would fix the
     wording, but a scheduled run that auto-commits is exactly how numbers drift unwatched; the safer design is to
     schedule it and gate the commit steps on `github.event_name != 'schedule'`, so a drift shows as a failed check
     rather than a silent commit.
   - Project 16: per-vehicle class accuracy 57.1%, cars mislabelled as buses, on the synthetic junction. Fixable
     without owner data, but tuning a classifier on synthetic scenes risks buying accuracy that does not transfer.
   - Projects 12, 14, 15 "Partly" rows in `COMPLIANCE.md` are all waiting on owner data (calibration, real RAW,
     real crops, a junction clip), not on code.

## What to watch out for

- **A run on a machine without a dataset used to delete that project's results.** Run `50133138382` rewrote both
  real-data files without projects 7 and 15 -- 569 lines gone, GPU provenance replaced by CPU -- because a runner has
  neither the Kaggle key nor the hand-imported car parks. `scripts/real_data_results.py` now carries such a project
  forward with the provenance of the run that produced it. Run `50141255014` then hit a merge conflict with the
  restore commit and **failed rather than clobbering**, which is the behaviour to keep. If you ever see
  `REAL_DATA_RESULTS.md` shrink by hundreds of lines, that is this bug returning.
- **Regenerating `reports/LABS.md` locally drifts unrelated numbers.** On this Windows machine it moved Harris box
  correlation 1.0000 -> 0.9999, its Gaussian figure 0.7767 -> 0.7766, and lab 1's kernel-tap difference
  5.2e-18 -> 2.8e-17, and rewrote all eight panel PNGs, some at 2-3x the size. Let CI write that file.
- **109 local, 107 on CI, and the difference is not a failure.** Two tests skip on CI by design because the datasets
  they read are not committed: `test_real_dataset_labels_are_self_consistent` (imported car parks) and
  `test_p15_tier_counts_match_the_distributed_dataset` (Kaggle-only Yonsei set). Keep the two figures reported apart.
  A skip is not a pass.
- **`git push` and `git pull` to this repo failed roughly one attempt in three** this session, with
  "Failed to connect to github.com port 443". Retry in a loop; it is not a repository problem.
- The CSV matrix is stored with **CRLF**. `git add` with `core.autocrlf=true` rewrites all 74 lines; stage it with
  `git -c core.autocrlf=false add docs/SUBMISSION_TRACEABILITY.csv` to keep the diff to the rows you changed.

## Readiness: 78/100

| Component | Weight | Score |
|---|---|---|
| Four milestones | 20 | 16 |
| 18 project pipelines | 25 | 22 |
| Dataset and real-world validation | 15 | 5.5 |
| Experimental correctness | 15 | 15 |
| README and documentation | 10 | 8 |
| Testing and CI | 10 | 9.5 |
| Accessibility and delivery | 5 | 2 |
| **Total** | **100** | **78** |

Reasoning for each deduction is in [`FINAL_SUBMISSION_AUDIT.md`](FINAL_SUBMISSION_AUDIT_2026-12-17.md). The verdict is unchanged:
**not ready for final submission**, and what is left is overwhelmingly evidence only the owner can produce.
