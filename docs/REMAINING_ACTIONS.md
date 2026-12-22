# Remaining actions (owner only)

This is the single list of what is left. Each item needs the
owner's physical presence, credentials, own words, or a decision by the owner or the TA. Ordered by how much it moves
the grade.

| # | Action | Why only the owner can do it | How | Closes |
|---|---|---|---|---|
| 1 | Take the self-captured photos and clips for projects 1-12 and 16 | The briefs say "self-captured"; generated images cannot stand in for them | Follow [`OWNER_CAPTURE_CHECKLIST.md`](OWNER_CAPTURE_CHECKLIST.md), drop files under `data/captures/`, run `python scripts/captures.py check` then `python scripts/captures.py run` | P01-P12, P16 data rows in the traceability CSV |
| 2 | Calibrate your own phone camera | Needs a printed checkerboard and your phone | Print a checkerboard of 10x7 squares (9x6 inner corners), take 15-20 photos, run `python scripts/calibrate_camera.py photos/checkerboard/ --cols 9 --rows 6 --square-mm 25 --out calibration.npz` (cols/rows count inner corners; measure your square size) | G-14, projects 7, 12, 16 |
| 3 | Capture one real RAW photo and the phone's own JPEG of the same scene | Needs your phone in a RAW/Pro mode | Save both under `data/captures/p11_isp/`, then `python scripts/captures.py run` | Project 11 stretch |
| 4 | Send the TA the four questions | Instructor decision. Nothing in the repository documents any TA approval | The message is ready in [`OWNER_CAPTURE_CHECKLIST.md`](OWNER_CAPTURE_CHECKLIST.md#message-for-the-ta); record the answers in `docs/COMPLIANCE.md` | G-12, G-14, G-18, access |
| 5 | Confirm which topics labs 5, 7, 8 and 9 cover | Two of them are not named in the guide | Check the syllabus and update [`LAB_MAPPING.md`](LAB_MAPPING.md) | G-18 |
| 6 | Let the deepfake result (project 15) be rerun **on a runner** | Already rerun locally with provenance (56.1% classical, 55.1% frozen backbone on CPU on 19 December 2026, difficulty tiers verified); only CI repeatability is left, and the Yonsei dataset is only on Kaggle, which needs your account | Add `KAGGLE_USERNAME` and `KAGGLE_KEY` as repository Actions secrets (Settings > Secrets and variables > Actions), then run the "Real-data results" workflow from the Actions tab. Never commit `kaggle.json` | P15 data row |
| 7 | Optional: publish the private Hugging Face copy of the demo (the public browser demo is already live at https://static-publish.vercel.app) | Needs your Hugging Face token and your decision to publish | Create the private Static Space, add the `HF_TOKEN` Actions secret, run "Deploy free private Static Space" (see `space-static/DEPLOYMENT.md`) | G-16 |
| 8 | Decide on the loose archives next to the repository | They are your files | [`DATASET_CLEANUP_CANDIDATES.md`](DATASET_CLEANUP_CANDIDATES.md): 1.39 GB is already extracted in `data/`, 3.98 GB is used by no code | Storage under 2 GB on the whole machine |
| 9 | Give the instructor access | The repository is private | Add the instructor/TA as collaborators, or change visibility yourself | Delivery |
| 10 | Decide on commit authorship | Recent commits are authored "Claude" with a co-author trailer | Keep, or squash-merge the pull request under your name | - |
| 11 | Optional: LinkedIn post | Your account | Start from `docs/internal/LINKEDIN_DRAFT.md` | G-19 |
| 12 | Redeploy the browser demo | It is your Vercel project | `python scripts/build_static_site.py`, then deploy `outputs/static-publish`. The live page still says the TA accepted synthetic calibration | Accurate public claims |

Done since the first version of this list, so no longer owner actions: the real-data results for projects 13, 14, 17
and 18 and labs 10 and 11 were rerun on 17 December 2026 on a GitHub Actions runner from public sources
(`.github/workflows/real-data.yml`), with commit, backbone and dataset hashes recorded. Projects 7 and 15 were
rerun later the same day on the owner's machine, which has the hand-imported car parks and the Kaggle-only Yonsei
set, with the same provenance plus the compute device. Project 16 has since been run on one public car-park clip; it still has no junction footage.

## Code findings fixed

Code reviews on 19 December 2026 found problems that predated the changes under review (R1-R6 in the real-data rerun,
R7-R8 in the project 16 fix). All eight were fixed on 20 December 2026, each with a test that fails on the old code.
None of them changed a committed number: on Linux, where CI computes the dataset hashes, the R1 fix hashes the same
bytes as before.

| # | File | Problem | Fix |
|---|---|---|---|
| R1 | `scripts/real_data_results.py` (`dataset_fingerprints`) | The same dataset hashed differently on Windows and Linux (backslashes, case-insensitive sort) | Hashes and sorts by `relative_to(...).as_posix()` |
| R2 | `projects/m2_camera_pipeline/p07_parking.py` (`run`) | `data_source` said "clip arm synthetic" even with a real clip | The clip half of `data_source` is built from `video` |
| R3 | `projects/m2_camera_pipeline/p07_parking.py` (`run`) | Marked as real data even when no still was scored | `is_real_data` only when `bays_scored > 0`; the summary says nothing was scored |
| R4 | `scripts/import_parking.py` | Same-named PNGs in different tar folders overwrote each other | Duplicate file names are refused before extracting |
| R5 | `scripts/scan_secrets.py` | Files with spaces or non-ASCII names were skipped | `git ls-files -z`, split on `\0` |
| R6 | `scripts/check_links.py` | Same as R5 for Markdown link checks | Same fix as R5 |
| R7 | `projects/m2_camera_pipeline/p07_parking.py` (`run`) | A missing explicit `stills=` path was ignored | Raises `FileNotFoundError`; only the default location may be absent |
| R8 | `scripts/real_data_results.py` (`previous_results`) | An unparseable results file was read as empty, dropping carried results | Raises `ValueError`; reads with `encoding="utf-8"` |

Rules that hold while doing these: never commit tokens (the `HF_TOKEN` and Kaggle key go only in GitHub Actions
secrets), never commit photos of real ID cards or faces of people who did not agree, and strip GPS from photo
metadata (`scripts/captures.py check` reports any that still carry it).
