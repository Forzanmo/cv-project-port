# Final submission audit (22 December 2026)

**Verdict: published as a snapshot with open requirements, not as a complete submission. Estimated score: 84.5/100.** The software is finished to a submission standard. What
is missing is mostly evidence that only the owner can collect. The owner chose to submit
`v1.1.0-submission` on 22 December 2026 although some gates below are not met; `v1.0.0-submission` is unchanged. The test run on the
tagged commit is recorded on the [release page](https://github.com/Forzanmo/cv-project-port/releases/tag/v1.1.0-submission). This is our own estimate against weights set for this
audit. It is not a university grade, and the course may weigh things differently.

## Requirements still missing

Checked line by line against the two course documents; every row is in [`SUBMISSION_TRACEABILITY.csv`](SUBMISSION_TRACEABILITY.csv).
The portfolio guide sets the milestones and what each repository "should contain, at minimum". The catalog offers 18 briefs "for capstone
proposals and portfolio work" and does not say that all 18 are required.

**Mandatory: named in the guide**

| Requirement | State |
|---|---|
| Milestone 2: phone camera calibration | Missing. The tool works, but only on generated photos |
| Milestone 2: mini-ISP "from RAW" | Partly. It accepts RAW, but only simulated sensor data has been run |
| One repository per milestone | Unconfirmed. One repository holds the four milestones |
| Labs 5 to 9 | Three topics are done. The guide does not name the other two, so they need the syllabus |
| Instructor can open the repository | Missing. The guide does not ask for this in words, but a private repository cannot be graded |

**Mandatory for a brief you present: its data line**

| Projects | State |
|---|---|
| 1, 3, 4, 5, 6, 8, 9, 10, 12 | Missing: the brief says self-captured (project 6 asks for photos of a court). Pipelines run on generated scenes |
| 16 | Missing: junction footage and a few hundred labelled vehicle crops, own or public |
| 2, 7, 11 | Met: the briefs allow public dashcam clips, a public car-park dataset and simulated Bayer images. Earlier versions of this audit wrongly asked for own data |
| 13, 14, 15, 17, 18 | Met with public datasets. Own samples are only "ideally" or "for a demo" |

**Optional: stretch goals and suggestions**

| Item | State |
|---|---|
| Stretch goals for 13 projects | Done |
| 2 day and night | Only on generated frames |
| 11 comparison with the phone's JPEG | Needs a RAW and JPEG pair |
| 13 hosted diagnosis demo | Not done. The hosted demo classifies flowers |
| 16 speed, 17 rate of change | Run, but without a real calibration or a real crowd clip |
| Demo on Hugging Face Spaces | A browser demo is on Vercel instead |
| LinkedIn post | Draft only |

**The 18 pipelines:** all run. 14 meet their brief's pipeline line; 12, 14, 15 and 16 meet it partly. **The 13 labs:** 11 are covered, by 10 lab modules and
two projects; two have no topic in the guide.

## Score

| Category | Weight | Verified | Technical work could add | Owner could add | Instructor must confirm |
|---|---:|---:|---:|---:|---:|
| Four portfolio milestones | 20 | 17 | 0 | 2 | 1 |
| Eighteen pipelines | 25 | 22.5 | 1.5 | 1 | 0 |
| Dataset and real-world validation | 15 | 7.5 | 0 | 7.5 | 0 |
| Experimental correctness | 15 | 14.5 | 0 | 0.5 | 0 |
| README and documentation | 10 | 9.5 | 0.5 | 0 | 0 |
| Testing and CI | 10 | 9.5 | 0 | 0.5 | 0 |
| Accessibility and delivery | 5 | 4 | 0 | 0.5 | 0.5 |
| **Total** | **100** | **84.5** | **2** | **12** | **1.5** |

It was 84. The half point was the one withheld because project 14 had never been trained on real handwriting. It now has a word reader that was,
and it reads 57.0% of words it never saw. Correcting projects 2, 7 and 11 to "met" adds nothing: 8 of the 18 briefs have the data they ask for, which
is what about 7 of 15 points already stood for.

| Missing points | Reason |
|---|---|
| Milestones, 3 | No calibration of the owner's phone and no RAW/JPEG pair (2). One repository instead of four is not confirmed (1) |
| Pipelines, 2.5 | Project 14's own pipeline cannot read joined writing, project 15 is weak, project 13's diagnosis demo is not hosted (1.5). Projects 12 and 16 have no real markers or junction (1) |
| Data, 7.5 | No data of the required kind for projects 1, 3, 4, 5, 6, 8, 9, 10, 12 and 16 |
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
| Online demo | Pass | Redeployed on 22 December 2026 and tested in a real browser: https://static-publish.vercel.app shows all 18 projects; the browser versions of projects 1, 4, 5, 7 and 11, the results filter and the phone layout work, and the flower model named 4 of 5 validation photos correctly. It does not run all 18 projects |
| Dataset storage in the repository | Pass | 1,403,499,696 of 2,000,000,000 bytes ([report](DATASET_BUDGET_REPORT.md)) |
| Dataset storage on the whole machine | Over by choice | 2,272,026,647 bytes, down from 6,816,987,303 after 11 approved deletions. What is left over is the PlantVillage archive the owner chose to keep ([register](DATASET_CLEANUP_CANDIDATES.md)) |
| Data the briefs require | **Fail** | 10 projects still need it: [capture list](OWNER_CAPTURE_CHECKLIST.md) |
| TA answers | **Open** | No confirmation is documented anywhere in the repository |
| Instructor access | **Open** | The repository is private and its only collaborator is the owner. Steps: [owner setup guide](OWNER_SETUP_GUIDE.md#give-the-instructor-access) |
| Pull request #5 reviewed and merged | Pass, with a caveat | Merge commit `4c00650`; all seven GitHub Actions checks green on `9a6e2ea`. Graphify, an external automated reviewer, reviewed the commit before it; the fixes were merged before its second look, which it then skipped. No person has reviewed it |
| Pull request #6 reviewed and merged | Pass | Merge commit `6aac4b7`, documents only, all checks green on `108e93d` |
| Pull request #7 (this closure) | See its checks | https://github.com/Forzanmo/cv-project-port/pull/7 |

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

## Final code review (22 December 2026)

Two reviews of the code the owner's captures depend on: one by the assistant that wrote it, so not independent, and one by Graphify, an external
automated reviewer, on pull request #7. No person has reviewed the code.

| Finding | Outcome |
|---|---|
| Project 7 kept every frame of a clip in memory. Five minutes at 1080p needs about 56 GB, so the owner's clip would have crashed it | Fixed, with a test |
| Project 2 scored only the first 24 frames of a captured clip | Fixed: the whole clip is measured, with a test |
| Project 16 reads 600 frames, but the capture list asked for up to 3 minutes and compared the result with a full hand count | Fixed: the list asks for 20-second clips, and a clip read in part is not scored |
| Project 16 never forgets a lost track, so a new vehicle can inherit an old one's "already counted" mark | Not changed. Forgetting tracks after 10 frames corrected 1 of 56 synthetic counts, but gave 14 instead of 12 on the public clip with 4 vehicles. So part of that over-count is currently hidden |
| A frame that fails to decode could enter project 7's clip as empty (Graphify) | Fixed |
| The public page's code links lead to a private repository, and the page did not say so | Fixed |
| The README still said joined handwriting had never been measured | Fixed |

**Where more work was not worth it.** Deepfake detection was left alone: hand-made, frozen and artefact features have all been tried and the best is
60.0%, and a stronger result needs a larger dataset than the storage limit and time allow. The vehicle counter was left alone because its remaining errors
can only be judged on a real junction clip.

## Repeat checks on the learned projects

Projects 14 and 16 were evaluated again on a GitHub runner in [run 51139573735](https://github.com/Forzanmo/cv-project-port/actions/runs/51139573735). Project 16's counts were
identical. Project 14's real handwriting stayed at 0.1% word accuracy; its words composed from separate letters gave 48.3%
against the published 48.6%, a normal difference between machines.

- **Project 14, new word reader:** trained once in [run 51148472696](https://github.com/Forzanmo/cv-project-port/actions/runs/51148472696), 57.0% of 2,212 images of 558 unseen words,
  character error rate 11.6%. The run has not been repeated, and writers cannot be proven separate.
- **Project 15:** the JPEG-control experiment was repeated from cached features. Balanced accuracy 60.0% and ROC-AUC 0.642 came
  out the same, and no figure moved by more than 0.0007. Against fakes saved with the real photos' JPEG table it scores 61.0%
  and 0.652, so the result does not come from that shortcut. It remains a weak detector.
- **Project 18:** the official 400-image RetinaMNIST test split was repeated and matched to every recorded digit: sensitivity
  86.7%, specificity 71.3%, balanced accuracy 79.0%. On this project's own split, sensitivity is 90.7% and specificity 65.1%:
  more cases caught, more healthy eyes flagged. It is an educational prototype, not a validated medical system.
- **Projects 13 and 17:** unchanged at 85.3% accuracy and a count error of 30.76. Not retrained.

