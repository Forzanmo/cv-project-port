# Submission checklist

Tick each box only with the evidence named next to it. Source of every row: the portfolio guide's repository checklist
and the project catalog; the full list with IDs is [`SUBMISSION_TRACEABILITY.csv`](SUBMISSION_TRACEABILITY.csv).

## Done on the submission branch (evidence in the repo)

- [x] README: what and why, GIF, How to run, one-line Result, Built with (top-level and all four milestone READMEs)
- [x] `requirements.txt` with exact versions; `pip check` clean in a fresh venv (reports/FINAL_VERIFICATION.md)
- [x] `.gitignore` covers datasets, caches, checkpoints, large media
- [x] Code split across files (`cvkit/`, `projects/`, `labs/`)
- [x] MIT `LICENSE`
- [x] No keys or personal data (`python scripts/scan_secrets.py`: 0 findings; asset PNG/GIFs carry no EXIF)
- [x] All 18 projects run end to end from a fresh clone (`python -m reports.benchmark 2`)
- [x] Eight classical labs run (`python -m labs.run_all`)
- [x] Test suite passes (109 tests, `pytest`). All 109 pass locally; on CI 107 pass and two skip by design, because the datasets they read are not committed: `test_real_dataset_labels_are_self_consistent` needs the imported car parks and `test_p15_tier_counts_match_the_distributed_dataset` needs the Kaggle-only Yonsei set. The local and CI figures are deliberately reported apart: a skip is not a pass
- [x] README numbers match their source reports (`python scripts/check_claims.py`: 18 claims, 0 mismatches)
- [x] No broken relative links (`python scripts/check_links.py`)
- [x] Demo app starts and serves HTTP 200 (`python app.py`)
- [x] Lab 13 IoU table kept in the Milestone 4 README
- [x] Lab 12b's nondeterminism is measured, not hidden: three of its four subtractors are bit-reproducible, KNN is not, and the report carries the spread over five runs with the headline set to their mean (`reports/LABS.md`, lab 12 repeatability block)
- [x] Real-data results for projects 7, 13, 14, 15, 17, 18 and labs 10-11 rerun with torch from public sources, with provenance (`reports/REAL_DATA_RESULTS.md`, `reports/LABS.md`)
- [x] Dataset register with licences and capture checklists ([`DATASET_REGISTER.md`](DATASET_REGISTER.md), [`CAPTURE_CHECKLISTS.md`](CAPTURE_CHECKLISTS.md))

## Owner actions still open (see [`REMAINING_ACTIONS.md`](REMAINING_ACTIONS.md))

- [ ] Self-captured photos/clips for projects 1-12 and 16, scored with `scripts/captures.py run`
- [ ] Own phone calibrated with a printed checkerboard
- [ ] Real RAW photo plus the phone's JPEG for project 11
- [ ] Five "What I learned" sections in the owner's own words
- [ ] TA confirms the single monorepo is acceptable
- [ ] Syllabus confirms the lab 5-9 mapping
- [ ] Kaggle secrets added so project 15 can be rerun *on a runner* (it is already rerun locally with provenance)
- [ ] Online demo published (static Space, `HF_TOKEN` secret)
- [ ] Pull request #3 merged to `main` after CI passes on it, PRs #1 and #2 closed, `v1.0.0-submission` tagged
- [ ] Instructor/TA given access to the private repository
