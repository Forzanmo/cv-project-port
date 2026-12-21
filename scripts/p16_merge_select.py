"""Choose project 16's fragment-merge gap on synthetic tuning seeds only.

Background subtraction can cut one vehicle into several boxes, and each box then
gets its own track and its own count (on a public car-park clip, 4 cars were
counted 8 times). ``merge_fragments`` joins boxes within a gap. The gap is a free
parameter, so it is chosen here, once, on synthetic junction seeds that are neither
scored (0-3, ``scripts/vehicle_seeds.py``) nor used to train the classifier (11-14):

    python scripts/p16_merge_select.py

It writes every candidate's total absolute count error over the tuning seeds to
``reports/P16_MERGE_SELECTION.json``; the smallest error wins, ties to the smaller
gap. ``MERGE_GAP_PX`` in the project must equal the chosen gap (a test checks it).
The real clip is never used for this choice.
"""
import json
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

OUT = ROOT / "reports" / "P16_MERGE_SELECTION.json"
CANDIDATES = (0, 4, 8, 12, 16, 24, 32)
TUNING_SEEDS = tuple(range(20, 28))


def evaluate(gap, seeds=TUNING_SEEDS):
    from projects.m4_motion_segmentation import p16_vehicle_counter as p16
    old = p16.MERGE_GAP_PX
    p16.MERGE_GAP_PX = gap
    try:
        per_seed = {}
        for s in seeds:
            m = p16.run(seed=s).metrics
            per_seed[str(s)] = {"counted": m["counted_total"], "true": m["true_total"],
                                "abs_error": abs(m["counted_total"] - m["true_total"])}
    finally:
        p16.MERGE_GAP_PX = old
    return {"gap_px": gap, "total_abs_count_error": sum(v["abs_error"] for v in per_seed.values()),
            "per_seed": per_seed}


def choose(candidates):
    return min(candidates, key=lambda c: (c["total_abs_count_error"], c["gap_px"]))["gap_px"]


def main():
    results = []
    for gap in CANDIDATES:
        r = evaluate(gap)
        print(f"gap {gap:3d} px: total abs count error {r['total_abs_count_error']}")
        results.append(r)
    chosen = choose(results)
    commit = subprocess.run(["git", "rev-parse", "HEAD"], cwd=ROOT, capture_output=True, text=True).stdout.strip()
    OUT.write_text(json.dumps({
        "generated_utc": time.strftime("%Y-%m-%d %H:%M UTC", time.gmtime()), "commit": commit,
        "tuning_seeds": list(TUNING_SEEDS), "scored_seeds_not_used": [0, 1, 2, 3],
        "classifier_training_seeds_not_used": [11, 12, 13, 14],
        "criterion": "smallest total absolute count error over the tuning seeds; ties to the smaller gap",
        "data": "synthetic junction only; no real clip was used",
        "candidates": results, "chosen_gap_px": chosen}, indent=1), encoding="utf-8")
    print(f"chosen gap: {chosen} px")
    return chosen


if __name__ == "__main__":
    main()
