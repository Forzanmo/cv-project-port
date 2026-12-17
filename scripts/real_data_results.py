"""Run every project that has real data under ``data/`` and write the results.

CI has no datasets, so its scoreboard is synthetic. Run this locally after adding
datasets (see docs/DATASET_REGISTER.md); it writes

* ``reports/REAL_DATA_RESULTS.md``   the human-readable results, and
* ``reports/real_data_results.json`` the same metrics plus the provenance a reader
  needs to trust them: commit, Python, backbone, seed, and a SHA-256 of every
  dataset file that was read.

Use the frozen backbone the README numbers come from:

    CVKIT_BACKBONE=torch CVKIT_BACKBONE_STRICT=1 python scripts/real_data_results.py
"""
import hashlib
import json
import os
import platform
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from cvkit import registry  # noqa: E402


def _git(*args):
    try:
        return subprocess.check_output(["git", *args], cwd=ROOT, text=True).strip()
    except Exception:  # noqa: BLE001
        return None


def dataset_fingerprints(data_dir=ROOT / "data", max_files=200000):
    """SHA-256 per top-level dataset entry (a file, or a folder hashed file by file)."""
    out = {}
    if not data_dir.exists():
        return out
    for entry in sorted(data_dir.iterdir()):
        files = [entry] if entry.is_file() else sorted(p for p in entry.rglob("*") if p.is_file())[:max_files]
        h = hashlib.sha256()
        for f in files:
            h.update(str(f.relative_to(data_dir)).encode())
            with open(f, "rb") as fh:
                for chunk in iter(lambda: fh.read(1 << 20), b""):
                    h.update(chunk)
        out[entry.name] = {"sha256": h.hexdigest(), "files": len(files)}
    return out


def main():
    rows = []
    for p in registry.all_projects():
        if not p.needs_dataset:
            continue
        r = p.run()
        if r.metrics.get("is_real_data"):
            rows.append((p, r))

    provenance = {
        "generated_utc": time.strftime("%Y-%m-%d %H:%M UTC", time.gmtime()),
        "commit": _git("rev-parse", "HEAD"),
        "working_tree_clean": _git("status", "--porcelain") == "",
        "python": platform.python_version(), "platform": platform.platform(),
        "CVKIT_BACKBONE": os.environ.get("CVKIT_BACKBONE", "(unset: classical)"),
        "CVKIT_BACKBONE_STRICT": os.environ.get("CVKIT_BACKBONE_STRICT", "0"),
        "seed": 0, "datasets": dataset_fingerprints(),
    }
    L = ["# Results on real datasets", "",
         "Generated locally by `scripts/real_data_results.py` (CI has no datasets). "
         "Projects not listed have no real data yet. Provenance (commit, backbone, dataset hashes) "
         "is in `reports/real_data_results.json`.", "",
         f"- Commit: `{provenance['commit']}` (clean tree: {provenance['working_tree_clean']})",
         f"- Python {provenance['python']}, backbone setting `{provenance['CVKIT_BACKBONE']}`",
         f"- Generated {provenance['generated_utc']}", ""]
    for p, r in rows:
        L += [f"## {p.id}. {p.title}", "", f"- Data: {r.metrics['data_source']}", f"- {r.summary}", "",
              "```json", json.dumps({k: v for k, v in r.metrics.items() if k not in ("confusion_matrix",)},
                                    indent=1, default=str), "```", ""]
    (ROOT / "reports/REAL_DATA_RESULTS.md").write_text("\n".join(L))
    (ROOT / "reports/real_data_results.json").write_text(json.dumps(
        {"provenance": provenance,
         "results": [{"id": p.id, "title": p.title, "summary": r.summary, "metrics": r.metrics}
                     for p, r in rows]}, indent=1, default=str))
    print("\n".join(L[:60]))


if __name__ == "__main__":
    main()
