"""Turn the aerial car-park archives into a dataset project 7 can be scored on.

The source is two tarballs of matched PNGs: ``images.tar.gz`` holds the clean
aerial frames, ``boxes.tar.gz`` holds the same frames with one rectangle drawn
per marked bay -- blue for a free bay, red for an occupied one. There is no
coordinate file, so the geometry and the labels have to be read back out of the
drawing.

Two rules shape how that is done.

*The overlay is never a model input.* Only ``images/`` is fed to project 7. A
run on the drawn frames would be scoring a detector on an image that already
contains the answer in saturated primaries, which is not parking detection.
The overlay is opened here, once, to write ``annotations.json``, and then the
project reads only the clean frame and that file.

*The labels are the annotator's, not this script's.* Occupancy comes from the
colour the annotator drew, never from looking at the pixels inside the bay. If
the extractor cannot tell which colour bounds a bay it drops the bay and says
so, rather than guessing and quietly inventing ground truth.

Bay interiors are recovered as the holes the drawn lines enclose: the line mask
is inverted and labelled, so two bays that share a drawn edge stay separate --
which contour-following on the lines themselves does not manage.

    python scripts/import_parking.py --images images.tar.gz --boxes boxes.tar.gz

Writes ``data/parking/images/*.png`` and ``data/parking/annotations.json``.
"""

from __future__ import annotations

import argparse
import json
import sys
import tarfile
import tempfile
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

DIFF_THRESHOLD = 40        # a drawn pixel differs from the clean frame by at least this
MIN_BAY_AREA = 1200        # px; smaller holes are gaps between lines, not bays
MAX_BAY_AREA_FRAC = 0.08   # a hole bigger than this is the background, not a bay
MIN_COLOUR_PIXELS = 30     # fewer bounding pixels than this and the colour is a guess


def _extract(tar_path: Path, dest: Path) -> dict:
    """Extract a tarball of PNGs into ``dest``; returns ``{stem: path}``."""
    dest.mkdir(parents=True, exist_ok=True)
    with tarfile.open(tar_path) as tf:
        members = [m for m in tf.getmembers() if m.isfile() and m.name.lower().endswith(".png")]
        # Flattening would let two same-named PNGs from different folders overwrite
        # each other, or pair a frame with the wrong overlay: refuse instead.
        seen = {}
        for m in members:
            seen.setdefault(Path(m.name).name, []).append(m.name)
        dupes = {k: v for k, v in seen.items() if len(v) > 1}
        if dupes:
            listed = "; ".join(f"{k}: {', '.join(v)}" for k, v in sorted(dupes.items()))
            raise ValueError(f"{tar_path} has PNGs with the same file name in different folders: {listed}")
        for m in members:
            # flatten, and never let a member escape dest
            m.name = Path(m.name).name
        # filter="data" refuses absolute paths, links and odd modes: these
        # archives are downloaded data, so they are extracted as data.
        tf.extractall(dest, members=members, filter="data")
    return {p.stem: p for p in sorted(dest.glob("*.png"))}


def bays_from_overlay(clean: np.ndarray, overlay: np.ndarray) -> tuple[list[dict], dict]:
    """Recover one record per drawn bay from a clean/overlay pair."""
    diff = cv2.absdiff(clean, overlay).max(axis=2)
    drawn = diff > DIFF_THRESHOLD
    bgr = overlay.astype(np.int16)
    blue = drawn & (bgr[:, :, 0] > 120) & (bgr[:, :, 2] < 120)
    red = drawn & (bgr[:, :, 2] > 120) & (bgr[:, :, 0] < 120)

    # Close one-pixel breaks so a bay's outline encloses it; otherwise its
    # interior leaks into the background component and the bay is lost.
    line = cv2.morphologyEx(drawn.astype(np.uint8), cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8))
    # The drawn outlines are thin and anti-aliased, so a rectangle can have a
    # few-pixel gap where its line crosses a bright car roof. One gap is enough
    # for a bay's interior to leak into the road and be lost: closing alone
    # recovered 689 of the bays, closing then dilating recovers 850. Dilation
    # eats a pixel or two off each interior, which moves no bbox materially and
    # changes no label.
    line = cv2.dilate(line, np.ones((3, 3), np.uint8))
    # A bay at the edge of the frame is drawn as an open rectangle -- the frame
    # edge is its fourth side. Treating the border as drawn closes those, which
    # recovers the bays that would otherwise bleed into the background and be
    # dropped. The background itself stays one component and is still filtered
    # out by area.
    line[0, :] = line[-1, :] = line[:, 0] = line[:, -1] = 1
    n, labels, stats, centroids = cv2.connectedComponentsWithStats((line == 0).astype(np.uint8), 8)

    h, w = clean.shape[:2]
    max_area = MAX_BAY_AREA_FRAC * h * w
    blue_u8, red_u8 = blue.astype(np.uint8), red.astype(np.uint8)
    kernel = np.ones((5, 5), np.uint8)

    bays, skipped = [], {"too_small": 0, "too_large": 0, "ambiguous_colour": 0}
    for i in range(1, n):
        x, y, bw, bh, area = (int(v) for v in stats[i])
        if area < MIN_BAY_AREA:
            skipped["too_small"] += 1
            continue
        if area > max_area:
            skipped["too_large"] += 1
            continue
        # the drawn pixels that bound this hole
        comp = (labels == i).astype(np.uint8)
        ring = cv2.dilate(comp, kernel) - comp
        n_blue = int((ring & blue_u8).sum())
        n_red = int((ring & red_u8).sum())
        if max(n_blue, n_red) < MIN_COLOUR_PIXELS or n_blue == n_red:
            skipped["ambiguous_colour"] += 1
            continue
        occupied = n_red > n_blue
        cnts, _ = cv2.findContours(comp, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        poly = cv2.approxPolyDP(max(cnts, key=cv2.contourArea), 3, True).reshape(-1, 2)
        bays.append({
            "bbox": [x, y, bw, bh],
            "polygon": [[int(px), int(py)] for px, py in poly],
            "area_px": area,
            "occupied": bool(occupied),
            "label_source": "annotator's rectangle colour (red=occupied, blue=free)",
            "colour_pixels": {"red": n_red, "blue": n_blue},
        })
    bays.sort(key=lambda b: (b["bbox"][1] // 50, b["bbox"][0]))
    for k, b in enumerate(bays):
        b["id"] = k
    return bays, skipped


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--images", required=True, type=Path, help="tarball of clean frames")
    ap.add_argument("--boxes", required=True, type=Path, help="tarball of annotated frames")
    ap.add_argument("--out", type=Path, default=ROOT / "data" / "parking")
    args = ap.parse_args()

    for p in (args.images, args.boxes):
        if not p.exists():
            print(f"missing archive: {p}", file=sys.stderr)
            return 2

    out_images = args.out / "images"
    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        clean_map = _extract(args.images, tmp / "clean")
        over_map = _extract(args.boxes, tmp / "over")
        shared = sorted(set(clean_map) & set(over_map), key=lambda s: (len(s), s))
        if not shared:
            print("no matching file names between the two archives", file=sys.stderr)
            return 2
        out_images.mkdir(parents=True, exist_ok=True)

        frames, totals = [], {"bays": 0, "occupied": 0, "free": 0}
        skipped_all = {"too_small": 0, "too_large": 0, "ambiguous_colour": 0}
        for stem in shared:
            clean = cv2.imread(str(clean_map[stem]))
            overlay = cv2.imread(str(over_map[stem]))
            if clean is None or overlay is None or clean.shape != overlay.shape:
                print(f"  {stem}: unreadable or mismatched shapes, skipped", file=sys.stderr)
                continue
            bays, skipped = bays_from_overlay(clean, overlay)
            # only the clean frame is copied into the dataset
            cv2.imwrite(str(out_images / f"{stem}.png"), clean)
            occ = sum(b["occupied"] for b in bays)
            frames.append({"image": f"images/{stem}.png", "width": clean.shape[1],
                           "height": clean.shape[0], "n_bays": len(bays),
                           "n_occupied": occ, "n_free": len(bays) - occ,
                           "skipped": skipped, "bays": bays})
            totals["bays"] += len(bays)
            totals["occupied"] += occ
            totals["free"] += len(bays) - occ
            for k in skipped_all:
                skipped_all[k] += skipped[k]
            print(f"  {stem}: {len(bays)} bays ({occ} occupied, {len(bays)-occ} free)")

    doc = {
        "dataset": "aerial car park, 30 annotated frames",
        "source_archives": {"images": args.images.name, "boxes": args.boxes.name},
        "label_definition": "red rectangle = occupied bay, blue rectangle = free bay",
        "extraction": ("bay interiors are the holes enclosed by the drawn lines; the colour of "
                       "the enclosing line gives the label. The overlay is not part of the "
                       "dataset and is never used as model input."),
        "model_input": "images/*.png (clean frames only)",
        "n_frames": len(frames), "totals": totals, "skipped": skipped_all,
        "frames": frames,
    }
    (args.out / "annotations.json").write_text(json.dumps(doc, indent=1), encoding="utf-8")
    print(f"\n{len(frames)} frames, {totals['bays']} bays "
          f"({totals['occupied']} occupied / {totals['free']} free) -> {args.out}")
    if any(skipped_all.values()):
        print(f"skipped regions: {skipped_all}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
