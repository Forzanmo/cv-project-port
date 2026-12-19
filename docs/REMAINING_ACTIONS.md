# Remaining actions (owner only)

Everything that can be done without the owner's camera, accounts, voice or approval is done on the
`readme-submission-fixes` branch (draft pull request #3). This is the single list of what is left. Each item needs the
owner's physical presence, credentials, own words, or a decision by the owner or the TA. Ordered by how much it moves
the grade.

| # | Action | Why only the owner can do it | How | Closes |
|---|---|---|---|---|
| 1 | Take the self-captured photos and clips for projects 1-12 and 16 | The briefs say "self-captured"; generated images cannot stand in for them | Follow [`CAPTURE_CHECKLISTS.md`](CAPTURE_CHECKLISTS.md), drop files under `data/captures/`, run `python scripts/captures.py check` then `python scripts/captures.py run` | P01-P12, P16 data rows in the traceability CSV |
| 2 | Calibrate your own phone camera | Needs a printed checkerboard and your phone | Print a checkerboard of 10x7 squares (9x6 inner corners), take 15-20 photos, run `python scripts/calibrate_camera.py photos/checkerboard/ --cols 9 --rows 6 --square-mm 25 --out calibration.npz` (cols/rows count inner corners; measure your square size) | G-14, projects 7, 12, 16 |
| 3 | Capture one real RAW photo and the phone's own JPEG of the same scene | Needs your phone in a RAW/Pro mode | Save both under `data/captures/p11_isp/`, then `python scripts/captures.py run` | Project 11 stretch |
| 4 | Write or approve the five "What I learned" sections | The guide asks for a personal reflection; it cannot be written for you | Replace the "Pending owner review" blocks in `README.md` and the four milestone READMEs | G-05 |
| 5 | Ask the TA whether one monorepo with four milestone folders is accepted | Instructor decision. The README says the owner approved the monorepo; confirm that sentence is yours | Message the TA; record the answer in `docs/COMPLIANCE.md` | G-12 |
| 6 | Confirm which topics labs 5, 7, 8 and 9 cover | Two of them are not named in the guide | Check the syllabus and update [`LAB_MAPPING.md`](LAB_MAPPING.md) | G-18 |
| 7 | Let the deepfake result (project 15) be rerun **on a runner** | Already rerun locally with provenance (56.1% classical, 55.1% frozen backbone on CPU on 19 December 2026, difficulty tiers verified); only CI repeatability is left, and the Yonsei dataset is only on Kaggle, which needs your account | Add `KAGGLE_USERNAME` and `KAGGLE_KEY` as repository Actions secrets (Settings > Secrets and variables > Actions), then run the "Real-data results" workflow from the Actions tab. Never commit `kaggle.json` | P15 data row |
| 8 | Publish the online demo | Needs your Hugging Face token and your decision to publish | Create the private Static Space, add the `HF_TOKEN` Actions secret, run "Deploy free private Static Space" (see `space-static/DEPLOYMENT.md`) | G-16 |
| 9 | Merge pull request #3 and tag the release | Changes `main` and publishes a release | Mark PR #3 ready, merge after CI passes on it, close PRs #1 and #2 (their content is in this branch), then `git tag v1.0.0-submission && git push origin v1.0.0-submission` | Release gate |
| 10 | Give the instructor access | The repository is private | Add the instructor/TA as collaborators, or change visibility yourself | Delivery |
| 11 | Decide on commit authorship | Recent commits are authored "Claude" with a co-author trailer | Keep, or squash-merge the pull request under your name | - |
| 12 | Optional: LinkedIn post | Your account | Start from `docs/internal/LINKEDIN_DRAFT.md` | G-19 |

Done since the first version of this list, so no longer owner actions: the real-data results for projects 13, 14, 17
and 18 and labs 10 and 11 were rerun on 17 December 2026 on a GitHub Actions runner from public sources
(`.github/workflows/real-data.yml`), with commit, backbone and dataset hashes recorded. Projects 7 and 15 were
rerun later the same day on the owner's machine, which has the hand-imported car parks and the Kaggle-only Yonsei
set, with the same provenance plus the compute device. Project 16 is now the only project with no real data.

## Code findings left for later

Code reviews on 19 December 2026 found problems that predate the changes under review (R1-R6 in the real-data rerun, R7-R8 in the project 16 fix). They are not fixed yet,
and none of them changes a committed number.

| # | File | Problem | Fix |
|---|---|---|---|
| R1 | `scripts/real_data_results.py` (`dataset_fingerprints`) | The same dataset hashes differently on Windows and Linux: the hashed relative path uses backslashes on Windows, and `sorted()` on paths ignores case on Windows only | Hash `relative_to(...).as_posix()` and sort by that string |
| R2 | `projects/m2_camera_pipeline/p07_parking.py` (`run`) | With `annotations.json` present, `data_source` always says "clip arm synthetic", even when a real clip is passed | Build the clip half of `data_source` from `video`, as `clip_kind` does |
| R3 | `projects/m2_camera_pipeline/p07_parking.py` (`run`) | Project 7 is marked as real data even when no still was scored (images missing or fewer than 3 bays each), so a broken import could overwrite the 80.5% entry with 0 bays | Set `is_real_data` only when `bays_scored > 0` |
| R4 | `scripts/import_parking.py` | Tar members are flattened to their file names, so two PNGs with the same name in different folders overwrite each other or pair with the wrong overlay | Refuse or report duplicate file names before extracting |
| R5 | `scripts/scan_secrets.py` | `git ls-files` output is split on whitespace, so a tracked file with a space or non-ASCII character in its name is skipped silently | Use `git ls-files -z` and split on `\0` |
| R6 | `scripts/check_links.py` | Same splitting problem as R5: such Markdown files are never link-checked | Same fix as R5 |
| R7 | `projects/m2_camera_pipeline/p07_parking.py` (`run`) | A `stills=` path that does not exist is ignored, so the run silently reports only the synthetic clip | Raise `FileNotFoundError` for an explicit `stills=` path; fall back silently only for the default |
| R8 | `scripts/real_data_results.py` (`previous_results`) | A committed results file that exists but cannot be parsed (merge conflict, truncated write) is read as empty, so the next run drops every project it did not measure | Raise when the file exists but does not parse; read it with `encoding="utf-8"` |

Rules that hold while doing these: never commit tokens (the `HF_TOKEN` and Kaggle key go only in GitHub Actions
secrets), never commit photos of real ID cards or faces of people who did not agree, and strip GPS from photo
metadata (`scripts/captures.py check` reports any that still carry it).
