"""Record project 9's OCR stretch result as a committed, reproducible file.

The OCR numbers quoted in the README came from a local easyocr run that left no
results file. This script reruns that experiment on the seeded synthetic cards
and writes ``reports/ocr_results.json`` with the engine, versions and per-run
numbers, so the figures can be checked. Needs an OCR engine:

    pip install pytesseract   # plus the tesseract binary, or
    pip install --no-deps easyocr pyclipper python-bidi shapely ninja   # needs torch

Usage: python scripts/ocr_evidence.py [n_seeds]
"""
import json
import platform
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from projects.m2_camera_pipeline import p09_id_rectifier as p09  # noqa: E402

CONDITIONS = ("clean", "shadow", "night", "harsh_sun")


def main(n_seeds=3):
    runs = []
    for cond in CONDITIONS:
        for seed in range(n_seeds):
            try:
                m = p09.run(condition=cond, enhance=True, run_ocr=True, seed=seed).metrics
            except Exception as exc:  # noqa: BLE001 - a failed run is recorded, never dropped
                runs.append({"condition": cond, "seed": seed, "error": repr(exc)})
                continue
            runs.append({"condition": cond, "seed": seed,
                         "before": m.get("ocr_char_accuracy_before"), "after": m.get("ocr_char_accuracy_after"),
                         "engine": m.get("ocr_engine"), "ocr_available": m.get("ocr_available")})
    if not any(r.get("ocr_available") for r in runs):
        sys.exit("No OCR engine answered; install one (see the docstring). Nothing written.")
    summary = {}
    for cond in CONDITIONS:
        ok = [r for r in runs if r["condition"] == cond and r.get("after") is not None]
        summary[cond] = {"n_ok": len(ok), "n_failed": sum(r["condition"] == cond for r in runs) - len(ok),
                         "mean_before": round(sum(r["before"] for r in ok) / len(ok), 4) if ok else None,
                         "mean_after": round(sum(r["after"] for r in ok) / len(ok), 4) if ok else None}
    commit = subprocess.run(["git", "rev-parse", "HEAD"], cwd=ROOT, capture_output=True, text=True).stdout.strip()
    out = {"generated_utc": time.strftime("%Y-%m-%d %H:%M UTC", time.gmtime()), "commit": commit,
           "python": platform.python_version(), "data": "seeded synthetic ID cards (not real photos)",
           "summary": summary, "runs": runs}
    (ROOT / "reports/ocr_results.json").write_text(json.dumps(out, indent=1))
    print(json.dumps(summary, indent=1))


if __name__ == "__main__":
    main(int(sys.argv[1]) if len(sys.argv) > 1 else 3)
