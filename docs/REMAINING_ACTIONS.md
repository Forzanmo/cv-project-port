# Remaining actions (owner only)

Everything that can be done without the owner's camera, accounts, voice or approval is done on the
`readme-submission-fixes` branch. What is left needs one of those. Ordered by how much it moves the grade.

| # | Action | Why only the owner can do it | How | Closes |
|---|---|---|---|---|
| 1 | Take the self-captured photos and clips for projects 1-12 and 16 | The briefs say "self-captured"; generated images cannot stand in for them | Follow [`CAPTURE_CHECKLISTS.md`](CAPTURE_CHECKLISTS.md), drop files under `data/captures/`, run `python scripts/captures.py check` then `python scripts/captures.py run` | P01-P12, P16 data rows in the traceability CSV |
| 2 | Re-run the real-data results with torch at the final commit | The datasets (Zenodo, Hugging Face, Kaggle) are not reachable from the verification machine, and the current `REAL_DATA_RESULTS.md` is partly stale (projects 15 and 18) | `pip install -r requirements-torch.txt`, then `CVKIT_BACKBONE=torch CVKIT_BACKBONE_STRICT=1 python scripts/real_data_results.py`; commit `reports/real_data_results.json` and the regenerated markdown | P13-P18 data rows, results manifest staleness |
| 3 | Re-run labs 10 and 11 with torch | Same; their numbers are carried forward from commit `b44365b` | `python -m labs.run_all --heavy` | G-15 |
| 4 | Calibrate your own phone camera | Needs a printed checkerboard and your phone | Print a checkerboard of 10x7 squares (9x6 inner corners), take 15-20 photos, run `python scripts/calibrate_camera.py photos/checkerboard/ --cols 9 --rows 6 --square-mm 25 --out calibration.npz` (cols/rows count inner corners; measure your square size) | G-14, projects 7, 12, 16 |
| 5 | Write or approve the five "What I learned" sections | The guide asks for a personal reflection; it cannot be written for you | Replace the "Pending owner review" blocks in `README.md` and the four milestone READMEs | G-05 |
| 6 | Ask the TA whether one monorepo with four milestone folders is accepted | Instructor decision. The README says the owner approved the monorepo; confirm that sentence is yours | Message the TA; record the answer in `docs/COMPLIANCE.md` | G-12 |
| 7 | Confirm which topics labs 5, 7, 8 and 9 cover | Two of them are not named in the guide | Check the syllabus and update [`LAB_MAPPING.md`](LAB_MAPPING.md) | G-18 |
| 8 | Publish the online demo | Needs your Hugging Face token and your decision to publish | Create the private Static Space, add the `HF_TOKEN` Actions secret, run "Deploy free private Static Space" (see `space-static/DEPLOYMENT.md`) | G-16 |
| 9 | Merge the branch and tag the release | Changes `main` and publishes a release | Open a pull request from `readme-submission-fixes` to `main`, merge after CI passes, close PRs #1 and #2 (their content is merged into this branch), then `git tag v1.0.0-submission && git push origin v1.0.0-submission` | Release gate |
| 10 | Give the instructor access | The repository is private | Add the instructor/TA as collaborators, or change visibility yourself | Delivery |
| 11 | Decide on commit authorship | Recent commits are authored "Claude" with a co-author trailer | Keep, or squash-merge the pull request under your name | - |
| 12 | Optional: LinkedIn post | Your account | Start from `docs/LINKEDIN_DRAFT.md` | G-19 |

Rules that hold while doing these: never commit tokens (the `HF_TOKEN` goes only in GitHub Actions secrets), never
commit photos of real ID cards or faces of people who did not agree, and strip GPS from photo metadata
(`scripts/captures.py check` reports any that still carry it).
