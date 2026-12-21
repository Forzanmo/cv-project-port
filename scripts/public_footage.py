"""Run the projects whose briefs allow public footage on the public clips in data/captures/.

The capstone catalog allows public data for two Tier 1-2 projects only: project 2
("own footage, or public dashcam datasets") and project 16 ("self-captured or
public traffic-camera footage"). Every other Tier 1-2 project needs the owner's own
captures. This script reports on the public clips separately from
``scripts/captures.py``, so they are never presented as self-captured.

    python scripts/public_footage.py

writes ``reports/PUBLIC_FOOTAGE_RESULTS.md`` and ``reports/public_footage_results.json``.
Each clip is listed in ``PUBLIC_CLIPS`` with its source and licence; a file whose
SHA-256 differs from the registered one is reported with ``matches_register: false``
rather than inheriting that source. The clips themselves are git-ignored, never
committed; docs/DATASET_REGISTER.md says where to get them.

Project 2 has no ground truth, so it reports the lane-found rate and the steadiness
of the lane centre, never an accuracy.
"""
from __future__ import annotations

import hashlib
import json
import os
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
CAPTURES = Path(os.environ.get("CVKIT_CAPTURES", ROOT / "data" / "captures"))
REPORTS = Path(os.environ.get("CVKIT_REPORTS", ROOT / "reports"))
PROVENANCE = "public footage (not self-captured)"

UDACITY = ("github.com/udacity/CarND-Advanced-Lane-Lines at commit bdc7b23", "MIT")
# folder/file -> (project, source, licence, bytes, sha256, what it shows)
PUBLIC_CLIPS = {
    "p02_lane_detector/project_video.mp4": (
        2, *UDACITY, 25268015, "651949922042c223375d40bf8929def97dbb62c6ade651d1f5b08eea47127d5f",
        "daytime highway dashcam, 50.4 s"),
    "p02_lane_detector/challenge_video.mp4": (
        2, *UDACITY, 8137129, "81062ee3b472732828098c7798a6a459ff239e7add8e94de69042c806dd3369f",
        "daytime highway dashcam with patched asphalt and an overpass shadow, 16.1 s"),
    # No public fixed camera on a road or junction with a clear licence was found, so
    # project 16 uses this fallback, labelled as what it is everywhere it appears.
    "p16_vehicle_counter/car-detection.mp4": (
        16, "github.com/intel-iot-devkit/sample-videos at commit e9ab59c", "CC BY 4.0", 2811553,
        "d31e0ebf194cc16e50eea784e7c3b0b1bb7976a4fb9b3fec26cb92a6704cca34",
        "public car-park aisle clip, not a road or junction, 4 vehicles, cars only; fixed overhead camera, 30.2 s"),
}
P16_LABEL = "public car-park aisle clip, not a road or junction, 4 vehicles, cars only"


def hand_count(folder: Path, name: str):
    """True count for ``name`` from ``truth.csv`` (columns: file, true_count), or None."""
    path = folder / "truth.csv"
    if not path.exists():
        return None
    import csv
    # utf-8-sig: Excel and PowerShell 5.1 save a BOM, which would hide the "file" column.
    with open(path, newline="", encoding="utf-8-sig") as fh:
        for row in csv.DictReader(fh):
            if row.get("file") == name and row.get("true_count", "").strip():
                return int(row["true_count"])
    return None


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def measure(project: int, path: Path) -> dict:
    if project == 2:
        from projects.m1_classical_toolkit import p02_lane_detector as p2
        return p2.measure_video(path)
    if project == 16:
        import cv2

        from projects.m4_motion_segmentation import p16_vehicle_counter as p16
        # The hand count covers the whole clip, so read all of it, not the 600-frame default.
        cap = cv2.VideoCapture(str(path))
        n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
        cap.release()
        m = p16.run(video=str(path), max_frames=max(n, 600) + 10).metrics
        # The speed rests on an assumed metres-per-pixel scale, so it is left out.
        return {k: m[k] for k in ("frames_read", "fps_used", "frame_size", "line_y", "counted_total",
                                  "counted_down", "counted_up", "merge_gap_px", "counted_by_class",
                                  "classifier_trained_on", "classifier_backbone") if k in m}
    raise ValueError(f"no public-footage measurement for project {project}")


def main():
    rows, missing = [], []
    for key, (pid, source, licence, size, digest, what) in PUBLIC_CLIPS.items():
        path = CAPTURES / key
        if not path.exists():
            missing.append(key)
            continue
        got = sha256(path)
        row = {"project": pid, "file": path.name, "path": f"data/captures/{key}", "provenance": PROVENANCE,
               "source": source, "licence": licence, "bytes": path.stat().st_size, "sha256": got,
               "matches_register": got == digest, "shows": what, "metrics": None, "error": None}
        try:
            row["metrics"] = measure(pid, path)
        except (FileNotFoundError, ValueError) as exc:   # a bad download is a result, not a crash
            row["error"] = f"{type(exc).__name__}: {exc}"
            rows.append(row)
            continue
        if pid == 16:
            true = hand_count(path.parent, path.name)
            counted = row["metrics"]["counted_total"]
            row.update(true_count=true, count_error=None if true is None else counted - true,
                       abs_count_error=None if true is None else abs(counted - true),
                       count_error_pct=(round(100 * (counted - true) / true, 1) if true else None))
        rows.append(row)
    commit = subprocess.run(["git", "rev-parse", "HEAD"], cwd=ROOT, capture_output=True, text=True).stdout.strip()
    out = {"generated_utc": time.strftime("%Y-%m-%d %H:%M UTC", time.gmtime()), "commit": commit,
           "provenance": PROVENANCE, "rows": rows, "missing": missing}
    L = ["# Results on public footage (not self-captured)", "",
         "Generated by `scripts/public_footage.py` at commit "
         f"`{commit}`. The catalog allows public footage for projects 2 and 16 only; these clips are "
         "public footage (not self-captured). Sources, licences and SHA-256 are in "
         "[DATASET_REGISTER.md](../docs/DATASET_REGISTER.md) and `reports/public_footage_results.json`.", ""]
    measured = [r for r in rows if r["error"] is None]
    p2 = [r for r in measured if r["project"] == 2]
    if p2:
        L += ["## 2. Lane detector", "",
              "No ground truth exists for these clips, so these are not accuracy figures: *found* is the share "
              "of frames where that frame's own Hough lines gave both lane lines; *shown* is the share where the "
              "smoothed tracker draws a lane (it holds the last lane through misses); *centre jitter* is the "
              "frame-to-frame change of the smoothed lane centre at the bottom of the image. *Found* means the "
              "detector returned two lines, not that they are the right lines: nothing here checks them against "
              "the lane markings.", "",
              "| Clip | Shows | Frames | Found | Shown | Centre jitter median / p95 (px) | Centre offset std (px) | "
              "Matches register |", "|---|---|---|---|---|---|---|---|"]
        for r in p2:
            m = r["metrics"]
            L.append(f"| `{r['file']}` | {r['shows']} | {m['frames']} | {m['lane_found_pct']}% | "
                     f"{m['lane_shown_pct']}% | {m['centre_jitter_px_median']} / {m['centre_jitter_px_p95']} | "
                     f"{m['centre_offset_px_std']} | {'yes' if r['matches_register'] else 'NO'} |")
        L += ["", "No night clip: both clips are daytime, so the brief's day/night robustness is still untested "
              "on real footage.", ""]
    for r in (r for r in measured if r["project"] == 16):
        m = r["metrics"]
        L += ["## 16. Vehicle counter", "",
              f"Clip: `{r['file']}`, {P16_LABEL}. No public fixed camera on a road or junction with a clear "
              "licence was found, so this is a fallback, not the junction footage the brief describes.", "",
              "| Frames | Counting line (y) | Counted | Hand count | Error (counted - true) | Matches register |",
              "|---|---|---|---|---|---|",
              f"| {m['frames_read']} | {m['line_y']} | {m['counted_total']} | "
              f"{r['true_count'] if r['true_count'] is not None else 'none'} | "
              f"{r['count_error'] if r['count_error'] is not None else 'not scored'} | "
              f"{'yes' if r['matches_register'] else 'NO'} |", ""]
        if r["count_error_pct"] is not None:
            L += [f"**{m['counted_total']} counted vs {r['true_count']} true ({r['count_error_pct']:+g}%).**", ""]
        L += ["The hand count is every vehicle that crosses the line in the whole clip, in either direction, "
              "from `truth.csv`. The counter counts crossings in both directions "
              f"({m.get('counted_down', '?')} down, {m.get('counted_up', '?')} up here), with fragment merging "
              f"{'off' if not m.get('merge_gap_px') else 'at ' + str(m['merge_gap_px']) + ' px'} as chosen on "
              "synthetic seeds (`reports/P16_MERGE_SELECTION.json`): background subtraction cuts each car into "
              "several boxes and each box is counted. Its classifier is trained on "
              f"{m['classifier_trained_on'].replace('synthetic', 'synthetic crops from')}, not on real "
              "vehicles: trained on synthetic data, so its class labels are not evidence of anything and no "
              "class accuracy is reported. No speed is reported: the scale is assumed, not calibrated.", ""]
    failed = [r for r in rows if r["error"] is not None]
    if failed:
        L += ["Found but could not be measured: " + "; ".join(f"`{r['path']}` ({r['error']})" for r in failed), ""]
    if missing:
        L += ["Registered but not found on this machine: " + ", ".join(f"`{m}`" for m in missing), ""]
    REPORTS.mkdir(parents=True, exist_ok=True)
    (REPORTS / "public_footage_results.json").write_text(json.dumps(out, indent=1), encoding="utf-8")
    (REPORTS / "PUBLIC_FOOTAGE_RESULTS.md").write_text("\n".join(L), encoding="utf-8")
    print("\n".join(L))
    return out


if __name__ == "__main__":
    main()
