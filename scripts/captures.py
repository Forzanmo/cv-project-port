"""Check and run the self-captured data the Tier 1-2 briefs ask for.

Put your own photos and clips under ``data/captures/`` (git-ignored), one folder per
project, as listed in ``CAPTURE_SPEC`` below and in docs/OWNER_CAPTURE_CHECKLIST.md. Then:

    python scripts/captures.py check   # counts, unreadable files, duplicates, GPS in EXIF
    python scripts/captures.py run     # runs each project on every capture you supplied

``check`` writes ``reports/captures_manifest.json`` (file names, sizes, SHA-256; no image
content). ``run`` writes ``reports/CAPTURED_RESULTS.md`` and ``reports/captured_results.json``.
Optional ground truth goes in ``truth.csv`` inside a project folder, with a ``file`` column
and any of: ``true_value_egp`` (4), ``true_diameter_mm`` (8), ``expected_text`` (9),
``true_count`` (16). Rows with truth get an error column; rows without are marked
"no ground truth", never scored. ``calibration*.npz`` files in the captures folder (made
by ``scripts/calibrate_camera.py``) are passed to the projects that accept one (7, 8 and 12),
but only when the calibration photos had the same pixel size as the capture.

Nothing here invents data: a project with no captures is listed as missing.
"""
from __future__ import annotations

import csv
import hashlib
import os
import inspect
import json
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
CAPTURES = Path(os.environ.get("CVKIT_CAPTURES", ROOT / "data" / "captures"))
REPORTS = Path(os.environ.get("CVKIT_REPORTS", ROOT / "reports"))
IMG = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff", ".webp"}
VID = {".mp4", ".avi", ".mov", ".mkv"}

# folder, project id, kind (image|video|folder|raw_pair), minimum the brief asks for, what to capture
CAPTURE_SPEC = [
    ("p01_document_scanner", 1, "image", 30, "documents/pages at varied angles and lighting (brief: 30-50)"),
    ("p02_lane_detector", 2, "video", 2, "dashcam-style clips; at least one day and one night"),
    ("p03_panorama", 3, "folder", 1, "one sub-folder per panorama, 3+ photos with ~40% overlap"),
    ("p04_coin_counter", 4, "image", 10, "Egyptian coins on a plain background with an ID-1 card in frame"),
    ("p05_bubble_grader", 5, "folder", 1, "one sub-folder of 10-20 filled sheets + answer_key.txt"),
    ("p06_court_lines", 6, "image", 5, "a campus court from the stands or a fixed camera"),
    ("p07_parking", 7, "video", 1, "fixed-camera clip of a car park over time + bays.txt"),
    ("p08_produce_sizer", 8, "image", 10, "fruit next to an ID-1 card on a flat surface; measure true diameter"),
    ("p09_id_rectifier", 9, "image", 10, "ID- or tag-STYLE cards you made (no real IDs) under harsh mixed light"),
    ("p10_hdr", 10, "folder", 1, "one sub-folder per scene with 3+ bracketed exposures (tripod)"),
    ("p11_isp", 11, "raw_pair", 1, "a RAW (.dng or .npy) and the phone's JPEG of the same shot"),
    ("p12_ar_guide", 12, "video", 1, "video of printed ArUco markers (DICT_4X4_50) around campus"),
    ("p16_vehicle_counter", 16, "video", 1, "junction clip; optional crops/<car|bus|truck|motorcycle>/"),
]


def _files(folder: Path, exts):
    return sorted(p for p in folder.iterdir() if p.is_file() and p.suffix.lower() in exts) if folder.exists() else []


def _rel(path: Path) -> str:
    """Path for the evidence files, always with forward slashes.

    Evidence is compared across machines (Windows locally, Linux in CI), so the
    recorded path must not depend on the platform's separator.
    """
    try:
        return path.relative_to(ROOT).as_posix()
    except ValueError:
        return path.as_posix()


def _sha(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _has_gps(path: Path) -> bool:
    """True if a JPEG carries a GPS block in EXIF (location you may not want to publish)."""
    try:
        from PIL import Image
        with Image.open(path) as im:
            return 34853 in (im.getexif() or {})
    except Exception:  # noqa: BLE001
        return False


def items_for(folder: Path, kind: str):
    if kind == "image":
        return _files(folder, IMG)
    if kind == "video":
        return _files(folder, VID)
    if kind == "folder":
        return sorted(p for p in folder.iterdir() if p.is_dir() and p.name != "crops") if folder.exists() else []
    if kind == "raw_pair":
        return sorted(p for p in folder.iterdir() if p.suffix.lower() in {".dng", ".npy"}) if folder.exists() else []
    return []


def check():
    import cv2
    report, seen = {"generated_utc": time.strftime("%Y-%m-%d %H:%M UTC", time.gmtime()), "projects": []}, {}
    for name, pid, kind, minimum, what in CAPTURE_SPEC:
        folder = CAPTURES / name
        items = items_for(folder, kind)
        entry = {"project": pid, "folder": f"data/captures/{name}", "kind": kind, "found": len(items),
                 "minimum": minimum, "what": what, "unreadable": [], "gps_in_exif": [], "duplicates": [],
                 "files": []}
        for it in items:
            files = [it] if it.is_file() else [p for p in it.rglob("*") if p.is_file()]
            for f in files:
                digest = _sha(f)
                if digest in seen:
                    entry["duplicates"].append([_rel(f), seen[digest]])
                seen[digest] = _rel(f)
                if f.suffix.lower() in IMG and cv2.imread(str(f)) is None:
                    entry["unreadable"].append(f.name)
                if f.suffix.lower() in VID and not cv2.VideoCapture(str(f)).isOpened():
                    entry["unreadable"].append(f.name)
                if f.suffix.lower() in {".jpg", ".jpeg"} and _has_gps(f):
                    entry["gps_in_exif"].append(f.name)
                entry["files"].append({"path": _rel(f), "bytes": f.stat().st_size, "sha256": digest})
        entry["status"] = ("missing" if not items else "below brief minimum" if len(items) < minimum
                           else "problems" if entry["unreadable"] else "ok")
        report["projects"].append(entry)
        print(f"{name:24s} {entry['status']:20s} {len(items)}/{minimum}"
              + (f"  GPS in {len(entry['gps_in_exif'])} file(s)" if entry["gps_in_exif"] else ""))
    (REPORTS / "captures_manifest.json").write_text(json.dumps(report, indent=1))
    return report


def _truth(folder: Path):
    path = folder / "truth.csv"
    if not path.exists():
        return {}
    with open(path, newline="", encoding="utf-8") as fh:
        return {row["file"]: row for row in csv.DictReader(fh)}


def _calibration_for(item: Path):
    """The calibration made at this capture's pixel size, or None. Intrinsics are in pixels,
    so a photo calibration would bend a video frame of another size the wrong way."""
    import cv2
    import numpy as np
    if item.suffix.lower() in IMG:
        frame = cv2.imread(str(item))
    elif item.suffix.lower() in VID:
        frame = cv2.VideoCapture(str(item)).read()[1]
    else:
        return None
    if frame is None:
        return None
    for path in sorted(CAPTURES.glob("calibration*.npz")):
        with np.load(path, allow_pickle=False) as z:
            if "size" in z.files and tuple(int(v) for v in z["size"]) == (frame.shape[1], frame.shape[0]):
                return str(path)
    return None


def _frame_count(path: Path):
    import cv2
    return int(cv2.VideoCapture(str(path)).get(cv2.CAP_PROP_FRAME_COUNT))


def _call(project, **kw):
    sig = inspect.signature(project.run).parameters
    return project.run(**{k: v for k, v in kw.items() if k in sig and v is not None})


def run():
    from cvkit import registry
    rows = []
    for name, pid, kind, _, _ in CAPTURE_SPEC:
        folder = CAPTURES / name
        project, truth = registry.get(pid), _truth(folder)
        for it in items_for(folder, kind):
            t = truth.get(it.name, {})
            kw = {"seed": 0}
            if kind == "image":
                kw.update(image=str(it), expected_text=t.get("expected_text"))
            elif kind == "video":
                bays = folder / "bays.txt"
                crops = folder / "crops"
                kw.update(video=str(it), bays=bays.read_text().strip() if bays.exists() else None,
                          crops_dir=str(crops) if crops.exists() else None)
            elif kind == "folder":
                key = it / "answer_key.txt"
                kw.update(folder=str(it), answer_key=key.read_text().strip() if key.exists() else None)
            elif kind == "raw_pair":
                jpg = next((p for p in folder.iterdir() if p.stem == it.stem and p.suffix.lower() in {".jpg", ".jpeg"}), None)
                kw.update(raw=str(it), phone_jpeg=str(jpg) if jpg else None)
            if pid == 9 and kw.get("expected_text"):
                kw["run_ocr"] = True
            try:
                kw["calibration"] = _calibration_for(it)      # dropped by _call where not accepted
                if pid == 2:            # the whole clip, not the short preview run() makes
                    from projects.m1_classical_toolkit.p02_lane_detector import measure_video
                    m = measure_video(it)
                    summary, ok = f"Both lane lines found in {m['lane_found_pct']}% of {m['frames']} frames", True
                else:
                    r = _call(project, **kw)
                    m, summary, ok = r.metrics, r.summary, True
            except Exception as exc:  # noqa: BLE001 - a failure is a result, recorded as such
                m, summary, ok = {}, f"{type(exc).__name__}: {exc}", False
            if pid == 16 and ok and _frame_count(it) > m["frames_read"]:
                summary += f" Only the first {m['frames_read']} of {_frame_count(it)} frames were read: not scored."
                t = {k: v for k, v in t.items() if k != "true_count"}
            row = {"project": pid, "input": _rel(it), "ok": ok, "summary": summary, "metrics": m}
            for key, metric in (("true_value_egp", "total_egp"), ("true_diameter_mm", "diameter_mm"),
                                ("true_count", "counted_total")):
                if t.get(key) and m.get(metric) is not None:
                    row[f"abs_error_vs_{key}"] = round(abs(float(m[metric]) - float(t[key])), 3)
            row["ground_truth"] = "supplied" if any(v for k, v in t.items() if k != "file") else "no ground truth"
            rows.append(row)
    commit = subprocess.run(["git", "rev-parse", "HEAD"], cwd=ROOT, capture_output=True, text=True).stdout.strip()
    out = {"generated_utc": time.strftime("%Y-%m-%d %H:%M UTC", time.gmtime()), "commit": commit, "rows": rows}
    (REPORTS / "captured_results.json").write_text(json.dumps(out, indent=1, default=str))
    L = ["# Results on self-captured data", "", f"Generated by `scripts/captures.py run` at commit `{commit}`.", "",
         "| Project | Input | OK | Ground truth | Summary |", "|---|---|---|---|---|"]
    L += [f"| {r['project']} | `{r['input']}` | {'yes' if r['ok'] else 'FAILED'} | {r['ground_truth']} | "
          f"{r['summary'].replace('|', '/')} |" for r in rows]
    missing = [n for n, pid, kind, _, _ in CAPTURE_SPEC if not items_for(CAPTURES / n, kind)]
    L += ["", "Projects with no captures yet: " + (", ".join(missing) if missing else "none")]
    (REPORTS / "CAPTURED_RESULTS.md").write_text("\n".join(L) + "\n")
    print("\n".join(L))


if __name__ == "__main__":
    {"check": check, "run": run}.get(sys.argv[1] if len(sys.argv) > 1 else "check", check)()
