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
- [x] Test suite passes on GitHub Actions; counts and run links are in [`FINAL_IMPROVEMENT_REPORT.md`](FINAL_IMPROVEMENT_REPORT.md) section D. Two tests skip there by design, because the car parks (project 7) and the Kaggle-only Yonsei set (project 15) are not committed. A skip is not a pass
- [x] README numbers match their source reports (`python scripts/check_claims.py`: 0 mismatches)
- [x] No broken relative links (`python scripts/check_links.py`)
- [x] Demo app starts and serves HTTP 200 (`python app.py`)
- [x] Lab 13 IoU table kept in the Milestone 4 README
- [x] Lab 12b's nondeterminism is measured, not hidden: three of its four subtractors are bit-reproducible, KNN is not, and the report carries the spread over five runs with the headline set to their mean (`reports/LABS.md`, lab 12 repeatability block)
- [x] Real-data results for projects 7, 13, 14, 15, 17, 18 and labs 10-11 rerun with torch from public sources, with provenance (`reports/REAL_DATA_RESULTS.md`, `reports/LABS.md`)
- [x] Dataset storage under 2 GB inside the repository ([`DATASET_BUDGET_REPORT.md`](DATASET_BUDGET_REPORT.md))
- [x] Dataset register with licences and capture checklists ([`DATASET_REGISTER.md`](DATASET_REGISTER.md), [`OWNER_CAPTURE_CHECKLIST.md`](OWNER_CAPTURE_CHECKLIST.md))

## Owner actions still open (see [`REMAINING_ACTIONS.md`](REMAINING_ACTIONS.md))

- [ ] Self-captured photos/clips for projects 1-12 and 16, scored with `scripts/captures.py run`
- [ ] Own phone calibrated with a printed checkerboard
- [ ] Real RAW photo plus the phone's JPEG for project 11
- [x] Five "What I learned" sections in the owner's own words
- [ ] TA confirms the single monorepo is acceptable
- [ ] Syllabus confirms the lab 5-9 mapping
- [ ] Kaggle secrets added so project 15 can be rerun *on a runner* (it is already rerun locally with provenance)
- [x] Online demo published: https://static-publish.vercel.app (browser demo; the full Gradio app is not hosted)
- [x] Pull request #3 merged to `main`, PRs #1 and #2 closed, `v1.0.0-submission` tagged
- [x] Pull request #4 merged on 22 December 2026 after CI passed on its head commit
- [x] Real handwritten Arabic words scored for project 14: 0.1% of 1,000 words; it cannot read joined writing
- [ ] Decision on the loose archives ([`DATASET_CLEANUP_CANDIDATES.md`](DATASET_CLEANUP_CANDIDATES.md))
- [ ] Labelled real vehicle crops and a junction clip for project 16
- [ ] Instructor/TA given access to the private repository
