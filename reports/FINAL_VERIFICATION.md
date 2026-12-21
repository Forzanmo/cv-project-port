# Final verification

Fresh clone of `readme-submission-fixes` at **`fadaf645e8b049004d1457be640ac2b77d0f6d00`**, fresh virtual environment, Python 3.13.18, Linux x86_64, 17 December 2026.
Nothing was pre-installed in the venv; every command below ran from the clone's root in this order.

| Step | Command | Exit code | Time |
|---|---|---|---|
| pip_install | `pip install -q -r requirements.txt` | 0 | 40s |
| pip_check | `pip check` | 0 | 0s |
| scan_secrets | `python scripts/scan_secrets.py` | 0 | 0s |
| check_links | `python scripts/check_links.py` | 0 | 0s |
| pytest | `python -m pytest -q` | 0 | 233s |
| benchmark | `python -m reports.benchmark 2` | 0 | 312s |
| labs | `python -m labs.run_all` | 0 | 45s |
| check_claims | `python scripts/check_claims.py` | 0 | 0s |
| captures_check | `python scripts/captures.py check` | 0 | 0s |
| static_demo_tests | `node space-static/test-isp.mjs` | 0 | 1s |
| app_http | `python app.py + GET http://127.0.0.1:7860/` | 0 | HTTP 200 |

All 11 steps exited 0. `pytest` ran 69 tests, all passed. `check_claims.py`: 18 claims, 0 mismatches (the two
project 15 claims are marked "not reproduced" and point at `reports/REAL_DATA_RESULTS_EARLIER.md`). The app served
HTTP 200 on port 7860.

## After the run

- The benchmark and lab runner rewrite `reports/SCOREBOARD.md`, `reports/LABS.md` and the eight lab panels. All eight
  regenerated panels are pixel-identical to the committed ones (they differ only in PNG encoding). The scoreboard
  differs only in its timestamp. `LABS.md` differs only in its timestamp and in marking labs 10 and 11 as carried
  forward, because this machine has no torch; every number in it is unchanged, including lab 12b this time.
- Lab 12b's KNN background subtractor has shown run-to-run differences before (mean IoU 0.7645 against 0.7638 at
  `67d5b4e`). It does not change any ranking or README claim.

## GitHub Actions on the same commit

- `run-all` on the pull request (69 tests, all 18 projects, eight labs, robustness benchmark, secret scan, link check,
  claim check, app start): success, run 50025977554. Same workflow on the push: success, run 50025966660.
- `Verify static browser demo`: success, runs 50025977517 (pull request) and 50025966642 (push).
- `Verify ML environment` (installs the torch requirements and loads the backbone): success, run 50025977476.

## Real-data and torch labs (GitHub Actions, `.github/workflows/real-data.yml`)

This machine cannot reach the dataset hosts and has no torch, so these ran on a GitHub-hosted runner with Python
3.13.18 and `CVKIT_BACKBONE=torch CVKIT_BACKBONE_STRICT=1`, from public sources only. The dependency list is in
`reports/ml-environment.lock.txt`; download hashes are in `reports/real_data_downloads.log`.

- Run 50014593871 at `96dfbd9`: projects 13, 14 and 18, labs 10 and 11. Labs 10 and 11 gave CNN 69.5% vs MLP 39.5%
  and transfer 88.5% vs from-scratch 43.5%.
- Run 50024473951 at `166ff8a` (clean tree): projects 13, 14, 17 and 18. Projects 13, 14 and 17 reproduced the
  earlier committed numbers exactly; project 18 gave identical results in both runs (70.9% against a 68.3%
  always-normal baseline and a 72.2% classical baseline).
- Not rerun: project 15 (the Yonsei set is only on Kaggle and the repository has no Kaggle secrets) and project 16 (no
  real junction clip exists yet).

## Not verified here

- **Self-captured data:** `scripts/captures.py check` reports every capture folder as missing (none collected yet).
- **Online demo:** live on Vercel at https://static-publish.vercel.app (public), deployed on 21 December 2026. The private Hugging Face Space still needs the owner's `HF_TOKEN` secret.
- **Merge into `main`:** CI must run again on the merge commit before tagging `v1.0.0-submission`.
