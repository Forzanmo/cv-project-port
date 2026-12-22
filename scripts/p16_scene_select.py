"""Can project 16 choose its tracker from the scene? Tune on synthetic seeds, then score once.

    python scripts/p16_scene_select.py

The comparison tracker assumes vehicles longer than wide; ``tracking.elongation`` measures
that on the clip. The threshold is chosen on tuning seeds 20-27 by total count error.
Both trackers and the automatic choice are then scored on seeds 60-79, which no earlier
selection used, and on two public clips counted by hand. The second clip was not used to
design either tracker; its hand count was fixed before either tracker was run on it.
Writes reports/P16_SCENE_SELECTION.json.
"""
import hashlib
import json
import subprocess
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
OUT = ROOT / "reports" / "P16_SCENE_SELECTION.json"
TUNING_SEEDS, HELD_OUT_SEEDS, SCENES = tuple(range(20, 28)), tuple(range(60, 80)), ("junction", "overhead")
CLIPS = [
    {"file": "data/captures/p16_vehicle_counter/car-detection.mp4", "vehicles": 4, "other_moving_objects": 0,
     "independent": False, "note": "the comparison tracker was designed after studying this clip"},
    {"file": "data/captures_public/person-bicycle-car-detection.mp4", "vehicles": 2, "other_moving_objects": 1,
     "independent": True, "note": "car park; two cars and one pedestrian cross the line, cyclists stay above it"}]


def both(frames, line_y):
    from cvkit import tracking
    k, c = (tracking.count_frames(frames, line_y, t) for t in ("kalman", "centroid"))
    return {"elongation": k["elongation"], "kalman": k["counted_total"], "centroid": c["counted_total"]}


def scene(job):
    import cv2

    from cvkit import synth
    cv2.setNumThreads(1)
    kind, seed = job
    frames, truth = synth.traffic_clip(60, seed=seed) if kind == "junction" else synth.overhead_traffic_clip(seed=seed)
    return {"scene": kind, "seed": seed, "true": truth["total"], **both(frames, truth["line_y"])}


def picked(row, threshold):
    v = row["elongation"]
    return "kalman" if v is not None and v >= threshold else "centroid"


def error(rows, how):
    return sum(abs(r[how if isinstance(how, str) else picked(r, how)] - r["true"]) for r in rows)


def pick_threshold(rows):
    """Lowest total count error; among equally good grid values, the middle one."""
    grid = [round(0.3 + 0.05 * i, 2) for i in range(55)]
    best = min(error(rows, t) for t in grid)
    ties = [t for t in grid if error(rows, t) == best]
    return ties[len(ties) // 2], [ties[0], ties[-1]], best


def main():
    with ProcessPoolExecutor(5) as ex:
        rows = list(ex.map(scene, [(s, n) for n in TUNING_SEEDS + HELD_OUT_SEEDS for s in SCENES]))
    tune = [r for r in rows if r["seed"] in TUNING_SEEDS]
    held = [r for r in rows if r["seed"] in HELD_OUT_SEEDS]
    threshold, tie_range, tuning_error = pick_threshold(tune)
    from projects.m4_motion_segmentation.p16_vehicle_counter import read_video
    clips = []
    for c in CLIPS:
        path = ROOT / c["file"]
        frames, _ = read_video(path, max_frames=100000)
        r = both(frames, int(frames[0].shape[0] * 0.62))
        clips.append({**c, "sha256": hashlib.sha256(path.read_bytes()).hexdigest(), "frames": len(frames), **r,
                      "auto_choice": picked(r, threshold), "auto": r[picked(r, threshold)]})

    def table(rs):
        return {"true": sum(r["true"] for r in rs), "clips": len(rs), "total_abs_count_error": {
            "centroid": error(rs, "centroid"), "kalman": error(rs, "kalman"), "auto": error(rs, threshold)},
            "auto_chose_kalman": sum(picked(r, threshold) == "kalman" for r in rs)}
    out = {
        "generated_utc": time.strftime("%Y-%m-%d %H:%M UTC", time.gmtime()),
        "commit": subprocess.run(["git", "rev-parse", "HEAD"], cwd=ROOT, capture_output=True, text=True,
                                 check=True).stdout.strip(),
        "tracking_sha256": hashlib.sha256((ROOT / "cvkit/tracking.py").read_bytes().replace(b"\r\n", b"\n")).hexdigest(),
        "tuning_seeds": list(TUNING_SEEDS), "held_out_seeds": list(HELD_OUT_SEEDS), "threshold": threshold,
        "equally_good_thresholds": tie_range, "tuning_total_abs_count_error": tuning_error,
        "held_out": {**{s: table([r for r in held if r["scene"] == s]) for s in SCENES}, "both": table(held)},
        "public_clips": clips, "rows": rows,
        "limitations": "Synthetic scenes come in two kinds that differ strongly in vehicle shape, so choosing between "
                       "them is easier than on real roads. Neither tracker tells a pedestrian from a vehicle. The public "
                       "clips hold six vehicles in total and neither shows a junction."}
    OUT.write_text(json.dumps(out, indent=1), encoding="utf-8")
    print(json.dumps({k: out[k] for k in ("threshold", "equally_good_thresholds", "tuning_total_abs_count_error",
                                          "held_out", "public_clips")}, indent=1))


if __name__ == "__main__":
    main()
