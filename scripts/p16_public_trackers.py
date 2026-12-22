"""Count one real clip with both of project 16's trackers and record the result.

    python scripts/p16_public_trackers.py

Reads the public car-park clip, whose vehicles were counted by hand, and writes
reports/P16_PUBLIC_CLIP_TRACKERS.json. No setting is chosen here: the comparison tracker's
come from reports/P16_TRACKER_SELECTION.json, which used synthetic scenes only.
"""
import hashlib
import json
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
OUT = ROOT / "reports" / "P16_PUBLIC_CLIP_TRACKERS.json"
CLIP = ROOT / "data" / "captures" / "p16_vehicle_counter" / "car-detection.mp4"
TRUE_COUNT = 4                       # hand count recorded in docs/DATASET_REGISTER.md


def scored(counted, true):
    return {**counted, "count_error": abs(counted["counted_total"] - true),
            "count_error_pct": round(100 * (counted["counted_total"] - true) / true, 1)}


def main():
    from cvkit import tracking
    from projects.m4_motion_segmentation import p16_vehicle_counter as p16
    from scripts.p16_tracker_select import count_original
    t0 = time.time()
    new = tracking.count_video(CLIP, tracker="kalman")
    t1 = time.time()
    frames, _ = p16.read_video(CLIP, max_frames=100000)
    height = frames[0].shape[0]
    old = {"counted_total": count_original(p16.detect(frames), height, int(height * 0.62))}
    t2 = time.time()
    git = lambda *a: subprocess.run(["git", *a], cwd=ROOT, capture_output=True, text=True).stdout.strip()  # noqa: E731
    result = {
        "clip": CLIP.relative_to(ROOT).as_posix(), "clip_sha256": hashlib.sha256(CLIP.read_bytes()).hexdigest(),
        "shows": "public car-park aisle clip, not a road or junction, 4 vehicles, cars only",
        "true_count": TRUE_COUNT, "frames_read": new["frames_read"],
        "comparison_tracker": scored({k: new[k] for k in ("counted_total", "counted_down", "counted_up")}, TRUE_COUNT),
        "original_tracker": scored(old, TRUE_COUNT),
        "seconds": {"comparison_tracker": round(t1 - t0, 1), "original_tracker": round(t2 - t1, 1)},
        "generated_utc": time.strftime("%Y-%m-%d %H:%M UTC", time.gmtime()), "commit": git("rev-parse", "HEAD"),
        "tracking_sha256": hashlib.sha256((ROOT / "cvkit/tracking.py").read_bytes().replace(b"\r\n", b"\n")).hexdigest(),
        "limitations": "Not a blind test: the tracker was designed after studying how this clip fails. No class accuracy."}
    # one key per line, nested objects on that line, so a claim can quote a whole result
    OUT.write_text("{\n" + ",\n".join(f" {json.dumps(k)}: {json.dumps(v)}" for k, v in result.items()) + "\n}\n",
                   encoding="utf-8")
    print(OUT.read_text(encoding="utf-8"))


if __name__ == "__main__":
    main()
