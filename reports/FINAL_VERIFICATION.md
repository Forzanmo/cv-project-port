# Final verification

Fresh clone of `readme-submission-fixes` at **`67d5b4e63a58ef4ef30c20abc2a669760dee530d`**, fresh virtual environment, Python 3.13.18, Linux x86_64, 17 December 2026.
Nothing was pre-installed in the venv; every command below ran from the clone's root in this order.

| Step | Command | Exit code | Time |
|---|---|---|---|
| pip_install | `pip install -q -r requirements.txt` | 0 | 34s |
| pip_check | `pip check` | 0 | 0s |
| scan_secrets | `python scripts/scan_secrets.py` | 0 | 0s |
| check_links | `python scripts/check_links.py` | 0 | 0s |
| pytest | `python -m pytest -q` | 0 | 265s |
| benchmark | `python -m reports.benchmark 2` | 0 | 328s |
| labs | `python -m labs.run_all` | 0 | 49s |
| check_claims | `python scripts/check_claims.py` | 0 | 0s |
| captures_check | `python scripts/captures.py check` | 0 | 0s |
| static_demo_tests | `node space-static/test-isp.mjs` | 0 | 0s |
| app_http | `python app.py + GET http://127.0.0.1:7860/` | 0 | HTTP 200 |

All 11 steps exited 0. `pytest` ran 69 tests, all passed. The app served HTTP 200 on port 7860.

## After the run

- The benchmark and lab runner rewrite `reports/SCOREBOARD.md`, `reports/LABS.md` and the eight lab panels. All eight
  regenerated panels are pixel-identical to the committed ones (they differ only in PNG encoding, because the
  committed copies were losslessly recompressed). The scoreboard differs only in its timestamp.
- One small run-to-run difference remains: lab 12b's KNN background subtractor scored mean IoU 0.7645 against the
  committed 0.7638 (stopped-object recall 0.28 against 0.27). It does not change any ranking or any README claim
  (`check_claims.py` passed). OpenCV's KNN subtractor is not bit-reproducible across runs here.
- An earlier verification of `19bf0bb` passed the same 11 steps and found lab 4's panel changing on every run
  (random match colours); fixed in `67d5b4e`, which is the commit verified above.

## GitHub Actions on the same commit

- `run-all` (tests, all 18 projects, eight labs, robustness benchmark, secret scan, link check, claim check, app start): success, run 49999203661
- `Verify static browser demo`: success, run 49999203662

## Not verified here

- **Real-data results** (projects 13-18, labs 10-11): the dataset hosts (Zenodo, Hugging Face) are blocked from this
  machine and torch is not installed, so `scripts/real_data_results.py` and `labs.run_all --heavy` were not run.
  `reports/REAL_DATA_RESULTS.md` is the earlier run, partly stale for projects 15 and 18 as its banner says.
- **Self-captured data:** `scripts/captures.py check` reports every capture folder as missing (none collected yet).
- **Online demo:** not deployed (needs the owner's `HF_TOKEN` secret and authorization).
- **Merge into `main`:** CI must run again on the merge commit before tagging `v1.0.0-submission`.
