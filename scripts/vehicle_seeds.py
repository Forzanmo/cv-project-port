"""Measure project 16 on the synthetic junction over several seeds.

One seed holds 5-7 vehicles, so a per-vehicle class accuracy from one seed moves
in steps of 14 points. This runs seeds 0-3 and writes them, their mean, and the
provenance a reader needs into ``reports/P16_SEEDS.json`` under a label, so a
"before" and an "after" measurement can sit side by side:

    python scripts/vehicle_seeds.py --label after

The training clips use seeds 11-14, so none of the scored seeds is seen in training.
"""
import argparse
import hashlib
import json
import os
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

OUT = ROOT / "reports" / "P16_SEEDS.json"
SOURCE = ROOT / "projects" / "m4_motion_segmentation" / "p16_vehicle_counter.py"
KEEP = ("per_vehicle_class_accuracy_pct", "per_vehicle_pairs", "counted_by_class", "true_by_class",
        "counted_total", "true_total", "class_correct_pct", "classifier_backbone", "classifier_trained_on")


def summarise(by_seed):
    """``{seed: metrics}`` -> the per-seed numbers, their mean, and the seeds where no car was found."""
    accs = [m["per_vehicle_class_accuracy_pct"] for m in by_seed.values()
            if m["per_vehicle_class_accuracy_pct"] is not None]      # None: no vehicle was counted
    return {"seeds": sorted(by_seed),
            "mean_per_vehicle_class_accuracy_pct": round(sum(accs) / len(accs), 1) if accs else None,
            "seeds_with_no_vehicle_scored": sorted(s for s, m in by_seed.items()
                                                   if m["per_vehicle_class_accuracy_pct"] is None),
            "seeds_with_no_car_found": sorted(s for s, m in by_seed.items()
                                              if m["true_by_class"].get("car", 0) and not m["counted_by_class"].get("car", 0)),
            "per_seed": {str(s): {k: m[k] for k in KEEP if k in m} for s, m in sorted(by_seed.items())}}


def write_label(path, label, entry):
    """Store ``entry`` under ``label`` in the JSON file, keeping every other label."""
    path = Path(path)
    doc = json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}
    doc[label] = entry
    path.write_text(json.dumps(doc, indent=1, sort_keys=True), encoding="utf-8")


def source_sha256(path=SOURCE):
    """SHA-256 of the P16 source with line endings normalised, so a Windows
    checkout (CRLF) and a Linux one (LF) give the same hash."""
    return hashlib.sha256(Path(path).read_bytes().replace(b"\r\n", b"\n")).hexdigest()


def source_matches_commit(commit, path=SOURCE):
    """True when the P16 source on disk is byte-for-byte the one in ``commit``
    (line endings normalised), so the recorded commit names the code that ran."""
    rel = Path(path).resolve().relative_to(ROOT).as_posix()
    try:
        committed = subprocess.check_output(["git", "show", f"{commit}:{rel}"], cwd=ROOT)
    except Exception:  # noqa: BLE001 - unknown commit or file: it cannot match
        return False
    return hashlib.sha256(committed.replace(b"\r\n", b"\n")).hexdigest() == source_sha256(path)

def _git(*args):
    try:
        return subprocess.check_output(["git", *args], cwd=ROOT, text=True).strip()
    except Exception:  # noqa: BLE001
        return None


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--label", required=True, help="name for this measurement, e.g. before or after")
    ap.add_argument("--seeds", type=int, default=4)
    args = ap.parse_args(argv)
    from cvkit import registry

    by_seed = {s: registry.get(16).run(seed=s).metrics for s in range(args.seeds)}
    entry = summarise(by_seed)
    entry["provenance"] = {
        "generated_utc": time.strftime("%Y-%m-%d %H:%M UTC", time.gmtime()),
        "commit": _git("rev-parse", "HEAD"),
        "working_tree_clean": _git("status", "--porcelain") == "",
        "p16_source_sha256": source_sha256(),
        "p16_source_matches_commit": source_matches_commit("HEAD"),
        "CVKIT_BACKBONE": os.environ.get("CVKIT_BACKBONE", "(unset: classical)"),
    }
    write_label(OUT, args.label, entry)
    print(json.dumps({k: entry[k] for k in ("mean_per_vehicle_class_accuracy_pct", "seeds_with_no_car_found")}))


if __name__ == "__main__":
    main()
