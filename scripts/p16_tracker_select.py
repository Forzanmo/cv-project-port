"""Choose the settings of project 16's "kalman" path on synthetic tuning seeds only.

Two kinds of tuning scene are used: ``synth.traffic_clip`` (the junction: blocks wider
than long that can drive through each other) and ``synth.overhead_traffic_clip`` (long
shaded vehicles that the original pipeline cuts into pieces). Every setting is scored by
its total absolute count error on the tuning seeds; ties go to the earlier candidate. The
chosen setting and the original centroid pipeline are then scored once on separate
held-out seeds. The real clip is never read here.

On the held-out seeds the chosen setting is better on the overhead scenes and worse on
the junction, where joining stacked pieces merges different vehicles. ``run`` therefore
uses it for real clips only and keeps the original tracker for the junction.

    python scripts/p16_tracker_select.py

writes ``reports/P16_TRACKER_SELECTION.json``. ``KALMAN_CONFIG`` must match it.
"""
import itertools
import json
import subprocess
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

OUT = ROOT / "reports" / "P16_TRACKER_SELECTION.json"
CANDIDATES = [{"history": h, "stack_gap": g, "gain": e}
              for h, g, e in itertools.product((20, 100, 300), (0.0, 0.25, 0.5), (False, True))]
TUNING_SEEDS = tuple(range(20, 28))
HELD_OUT_SEEDS = tuple(range(40, 60))
SCENES = ("junction", "overhead")


def count(dets, H, line_y, original=False):
    """Vehicles counted from per-frame boxes by the original tracker or the Kalman one.

    Counting only: as in ``run``, a vehicle must have been fully in view once.
    """
    from projects.m4_motion_segmentation import p16_vehicle_counter as p16
    tracker = p16.Tracker() if original else p16.KalmanTracker(line_y)
    total = 0
    for boxes in dets:
        for (x, y, w, h), tid in tracker.update(boxes).items():
            t = tracker.tracks[tid]
            if y > 2 and y + h < H - 2 and min(w, h) >= 8:
                t["cls"].append(0)
            d = (p16.crossing_direction(t["prev"][1], t["c"][1], line_y) if original else tracker.crossing(tid))
            if d and not t["counted"] and t["cls"]:
                t["counted"] = True
                total += 1
    return total


def score_scene(job):
    """All requested configurations on one scene. Frames are drawn once, and background
    subtraction runs once per (history, gain); only the box grouping differs after that."""
    import cv2

    from cvkit import synth
    from projects.m4_motion_segmentation import p16_vehicle_counter as p16
    cv2.setNumThreads(1)
    scene, seed, configs = job
    frames, truth = synth.traffic_clip(60, seed=seed) if scene == "junction" else synth.overhead_traffic_clip(seed=seed)
    H, line_y, raw, rows = frames[0].shape[0], truth["line_y"], {}, []
    for c in configs:
        if c is None:                                        # the original centroid pipeline
            n = count(p16.detect(frames), H, line_y, original=True)
        else:
            key = (c["history"], c["gain"])
            if key not in raw:
                raw[key] = p16.detect_whole(frames, c["history"], 0.0, c["gain"])
            n = count([p16.stack_fragments(b, c["stack_gap"]) for b in raw[key]], H, line_y)
        rows.append({"scene": scene, "seed": seed, "true": truth["total"], "counted": n})
    return rows


def total_error(rows):
    return sum(abs(r["counted"] - r["true"]) for r in rows)


def summarise(rows):
    out = {}
    for scene in SCENES:
        rs = [r for r in rows if r["scene"] == scene]
        if not rs:
            continue
        out[scene] = {"true": sum(r["true"] for r in rs), "counted": sum(r["counted"] for r in rs),
                      "total_abs_count_error": total_error(rs), "clips": len(rs),
                      "clips_exact": sum(r["counted"] == r["true"] for r in rs)}
    return out


def main():
    with ProcessPoolExecutor(8) as ex:
        jobs = [(s, seed, CANDIDATES) for s in SCENES for seed in TUNING_SEEDS]
        by_job = list(ex.map(score_scene, jobs))
        cands = [{**c, "total_abs_count_error": total_error([j[i] for j in by_job]),
                  "by_scene": summarise([j[i] for j in by_job])} for i, c in enumerate(CANDIDATES)]
        chosen = CANDIDATES[min(range(len(cands)), key=lambda i: (cands[i]["total_abs_count_error"], i))]
        held = list(ex.map(score_scene, [(s, seed, [None, chosen]) for s in SCENES for seed in HELD_OUT_SEEDS]))
    result = {
        "generated_utc": time.strftime("%Y-%m-%d %H:%M UTC", time.gmtime()),
        "commit": subprocess.run(["git", "rev-parse", "HEAD"], cwd=ROOT, capture_output=True, text=True).stdout.strip(),
        "data": "synthetic scenes only; no real clip was read. The overhead scene generator was written after "
                "looking at how the real car-park clip fails, so that clip is not a blind test of the design.",
        "criterion": "smallest total absolute count error over both scene types; ties to the earlier candidate",
        "tuning_seeds": list(TUNING_SEEDS), "held_out_seeds": list(HELD_OUT_SEEDS),
        "candidates": cands, "chosen": chosen,
        "held_out": {"centroid": summarise([h[0] for h in held]), "kalman": summarise([h[1] for h in held])}}
    OUT.write_text(json.dumps(result, indent=1), encoding="utf-8")
    for c in cands:
        print({k: c[k] for k in ("history", "stack_gap", "gain", "total_abs_count_error")})
    print("chosen", chosen)
    print("held out", json.dumps(result["held_out"], indent=1))
    return result


if __name__ == "__main__":
    main()
