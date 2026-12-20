"""Tests for the car-park annotation importer and project 7's still-image arm.

The importer reads ground truth out of a drawing, which is the kind of step that
can go quietly wrong, so these build an overlay whose answer is known and check
the labels come back exactly -- including the rule that the overlay itself must
never reach the model.
"""
from __future__ import annotations

import importlib.util
import json
from pathlib import Path

import cv2
import numpy as np
import pytest

SCRIPT = Path(__file__).resolve().parent.parent / "scripts" / "import_parking.py"

RED = (0, 0, 255)       # BGR, as the annotator drew it: occupied
BLUE = (255, 0, 0)      # free


def _load_script():
    spec = importlib.util.spec_from_file_location("import_parking", SCRIPT)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _scene(bays, w=640, h=400, seed=0):
    """A grey car park with a car drawn in each occupied bay, plus its overlay.

    ``bays`` is a list of ``(x, y, w, h, occupied)``. Returns ``(clean, overlay)``.
    """
    rng = np.random.default_rng(seed)
    clean = np.full((h, w, 3), 90, np.uint8)
    clean += rng.integers(0, 12, clean.shape, dtype=np.int16).astype(np.uint8)
    for (x, y, bw, bh, occupied) in bays:
        if occupied:                                   # a "car": a bright textured blob
            cv2.rectangle(clean, (x + 8, y + 12), (x + bw - 8, y + bh - 12), (200, 200, 205), -1)
            cv2.rectangle(clean, (x + 14, y + 30), (x + bw - 14, y + bh - 40), (60, 70, 60), -1)
    overlay = clean.copy()
    for (x, y, bw, bh, occupied) in bays:
        cv2.rectangle(overlay, (x, y), (x + bw, y + bh), RED if occupied else BLUE, 2)
    return clean, overlay


def test_bays_and_labels_come_back_exactly():
    mod = _load_script()
    bays = [(20, 40, 90, 200, True), (120, 40, 90, 200, False),
            (220, 40, 90, 200, True), (320, 40, 90, 200, True),
            (420, 40, 90, 200, False)]
    clean, overlay = _scene(bays)
    found, skipped = mod.bays_from_overlay(clean, overlay)

    assert len(found) == len(bays), f"expected {len(bays)} bays, got {len(found)}"
    assert skipped["ambiguous_colour"] == 0
    got = sorted((b["bbox"][0], b["occupied"]) for b in found)
    want = sorted((x, occ) for (x, _, _, _, occ) in bays)
    for (gx, gocc), (wx, wocc) in zip(got, want):
        assert gocc == wocc, "occupancy label does not match the drawn colour"
        assert abs(gx - wx) <= 6, f"bay x off by {abs(gx - wx)} px"


def test_label_follows_the_drawn_colour_not_the_pixels():
    """An empty bay drawn red must be reported occupied: the annotator decides."""
    mod = _load_script()
    bays = [(20, 40, 90, 200, False), (120, 40, 90, 200, False), (220, 40, 90, 200, False)]
    clean, _ = _scene(bays)
    overlay = clean.copy()
    # all three bays are empty; the annotator marked the middle one occupied
    for i, (x, y, bw, bh, _) in enumerate(bays):
        cv2.rectangle(overlay, (x, y), (x + bw, y + bh), RED if i == 1 else BLUE, 2)
    found, _ = mod.bays_from_overlay(clean, overlay)
    by_x = {b["bbox"][0] // 100: b for b in found}
    assert len(found) == 3
    assert by_x[1]["occupied"] is True and by_x[0]["occupied"] is False
    assert "colour" in by_x[1]["label_source"]


def test_bays_touching_the_frame_edge_are_recovered():
    """A bay whose rectangle runs off the frame is still a bay."""
    mod = _load_script()
    clean, _ = _scene([(0, 40, 90, 200, True), (120, 40, 90, 200, False)])
    overlay = clean.copy()
    # left bay is drawn open: its left side is the frame edge
    cv2.rectangle(overlay, (-5, 40), (90, 240), RED, 2)
    cv2.rectangle(overlay, (120, 40), (210, 240), BLUE, 2)
    found, _ = mod.bays_from_overlay(clean, overlay)
    assert len(found) == 2
    assert sorted(b["occupied"] for b in found) == [False, True]


def test_importer_writes_clean_frames_only(tmp_path):
    """The drawn overlay must not become a model input."""
    mod = _load_script()
    import tarfile

    bays = [(20, 40, 90, 200, True), (120, 40, 90, 200, False), (220, 40, 90, 200, True)]
    clean, overlay = _scene(bays)
    src = tmp_path / "src"
    src.mkdir()
    cv2.imwrite(str(src / "clean.png"), clean)
    cv2.imwrite(str(src / "over.png"), overlay)
    for name, member in (("images.tar.gz", "clean.png"), ("boxes.tar.gz", "over.png")):
        with tarfile.open(tmp_path / name, "w:gz") as tf:
            tf.add(src / member, arcname="7.png")

    out = tmp_path / "parking"
    import sys
    argv = sys.argv
    sys.argv = ["import_parking.py", "--images", str(tmp_path / "images.tar.gz"),
                "--boxes", str(tmp_path / "boxes.tar.gz"), "--out", str(out)]
    try:
        assert mod.main() == 0
    finally:
        sys.argv = argv

    doc = json.loads((out / "annotations.json").read_text())
    assert doc["n_frames"] == 1 and doc["totals"]["bays"] == 3
    assert doc["totals"]["occupied"] == 2 and doc["totals"]["free"] == 1

    written = cv2.imread(str(out / "images" / "7.png"))
    assert np.array_equal(written, clean), "the saved frame must be the clean one"
    # and it must not be the overlay: no saturated annotation colour survives
    diff = cv2.absdiff(written, overlay).max(axis=2)
    assert (diff > 40).sum() > 100, "saved frame is the overlay, not the clean image"


def test_project7_scores_the_stills_separately(tmp_path):
    """Still-image results must not be blended into the clip's numbers."""
    from projects.m2_camera_pipeline import p07_parking as p7

    bays = [(20, 40, 90, 200, True), (120, 40, 90, 200, False), (220, 40, 90, 200, True),
            (320, 40, 90, 200, False), (420, 40, 90, 200, True)]
    out = tmp_path / "parking"
    (out / "images").mkdir(parents=True)
    frames = []
    for i in range(3):
        clean, overlay = _scene(bays, seed=i)
        cv2.imwrite(str(out / "images" / f"{i}.png"), clean)
        mod = _load_script()
        found, _ = mod.bays_from_overlay(clean, overlay)
        frames.append({"image": f"images/{i}.png", "width": clean.shape[1],
                       "height": clean.shape[0], "n_bays": len(found),
                       "n_occupied": sum(b["occupied"] for b in found),
                       "n_free": sum(not b["occupied"] for b in found),
                       "skipped": {}, "bays": found})
    (out / "annotations.json").write_text(json.dumps({"dataset": "test", "frames": frames}))

    res = p7.evaluate_still_dataset(out / "annotations.json")
    assert res["frames_scored"] == 3 and res["bays_scored"] == 15
    assert res["temporal_cues_applicable"] is False, "MOG2 cannot apply to unrelated stills"
    assert "edge" in res["cue"]
    assert 0.0 <= res["per_bay"]["accuracy"] <= 1.0
    assert res["occupancy_count_mae"] is not None
    # the cue should actually work on this easy synthetic case
    assert res["per_bay"]["accuracy"] >= 0.8


@pytest.mark.skipif(not (Path(__file__).resolve().parent.parent
                         / "data" / "parking" / "annotations.json").exists(),
                    reason="real car-park dataset not imported on this machine")
def test_real_dataset_labels_are_self_consistent():
    """On the real import, occupied bays must be visibly busier than free ones."""
    root = Path(__file__).resolve().parent.parent / "data" / "parking"
    doc = json.loads((root / "annotations.json").read_text())
    assert doc["totals"]["bays"] > 100
    occ, free = [], []
    for fr in doc["frames"][:6]:
        img = cv2.imread(str(root / fr["image"]))
        for b in fr["bays"]:
            x, y, w, h = b["bbox"]
            patch = img[y:y + h, x:x + w]
            if patch.size:
                (occ if b["occupied"] else free).append(float(patch.std()))
    assert occ and free
    assert np.mean(occ) > np.mean(free) * 1.3, (
        "bays labelled occupied are not measurably busier than free ones: "
        "the colour-to-label mapping may be inverted")


def _write_stills(tmp_path):
    bays = [(20, 40, 90, 200, True), (120, 40, 90, 200, False), (220, 40, 90, 200, True),
            (320, 40, 90, 200, False), (420, 40, 90, 200, True)]
    out = tmp_path / "parking"
    (out / "images").mkdir(parents=True)
    frames = []
    mod = _load_script()
    for i in range(3):
        clean, overlay = _scene(bays, seed=i)
        cv2.imwrite(str(out / "images" / f"{i}.png"), clean)
        found, _ = mod.bays_from_overlay(clean, overlay)
        frames.append({"image": f"images/{i}.png", "width": clean.shape[1],
                       "height": clean.shape[0], "n_bays": len(found),
                       "n_occupied": sum(b["occupied"] for b in found),
                       "n_free": sum(not b["occupied"] for b in found),
                       "skipped": {}, "bays": found})
    (out / "annotations.json").write_text(json.dumps({"dataset": "test", "frames": frames}))
    return out / "annotations.json"


def test_project7_summary_leads_with_the_real_stills(tmp_path):
    """The headline must be the real-image number, not the synthetic clip's."""
    from projects.m2_camera_pipeline import p07_parking as p7
    res = p7.run(stills=str(_write_stills(tmp_path)), max_frames=10)
    assert res.summary.startswith("Real stills:")
    assert "synthetic clip" in res.summary.lower()
    assert res.summary.index("Real stills") < res.summary.lower().index("synthetic clip")


def test_project7_summary_labels_the_clip_as_synthetic(tmp_path, monkeypatch):
    from projects.m2_camera_pipeline import p07_parking as p7
    monkeypatch.setattr(p7, "DATASET_JSON", tmp_path / "missing.json")
    res = p7.run(max_frames=10)
    assert "synthetic clip" in res.summary.lower()
    assert "is_real_data" not in res.metrics


def test_project7_refuses_an_explicit_stills_path_that_does_not_exist(tmp_path):
    """R7: a typo in stills= must not quietly turn into a synthetic-only run."""
    from projects.m2_camera_pipeline import p07_parking as p7
    with pytest.raises(FileNotFoundError):
        p7.run(stills=str(tmp_path / "missing.json"), max_frames=10)


def test_project7_is_not_real_data_when_no_still_was_scored(tmp_path):
    """R3: annotations whose images are gone must not overwrite the committed result."""
    from projects.m2_camera_pipeline import p07_parking as p7
    ann = _write_stills(tmp_path)
    for png in (ann.parent / "images").glob("*.png"):
        png.unlink()
    res = p7.run(stills=str(ann), max_frames=10)
    assert res.metrics["is_real_data"] is False
    assert not res.summary.startswith("Real stills")
    assert "0 annotated bays" in res.metrics["data_source"]


def test_project7_data_source_names_a_real_clip_as_real(tmp_path):
    """R2: with a real clip passed, the clip half of data_source must not say synthetic."""
    from projects.m2_camera_pipeline import p07_parking as p7
    from cvkit import synth
    frames, boxes, _ = synth.parking_clip(12, 4, 0)
    h, w = frames[0].shape[:2]
    clip = tmp_path / "clip.avi"
    vw = cv2.VideoWriter(str(clip), cv2.VideoWriter_fourcc(*"MJPG"), 10, (w, h))
    for f in frames:
        vw.write(f)
    vw.release()
    bays = ";".join(",".join(str(int(v)) for v in b) for b in boxes)
    res = p7.run(video=str(clip), bays=bays, stills=str(_write_stills(tmp_path)), max_frames=10)
    assert res.metrics["data_source"].endswith("clip arm real")
    assert res.metrics["clip_evaluation"]["mode"] == "real clip"


def test_importer_refuses_duplicate_png_names_in_different_folders(tmp_path):
    """R4: flattening a/0.png and b/0.png would let one overwrite the other."""
    import tarfile

    mod = _load_script()
    img = np.zeros((4, 4, 3), np.uint8)
    for d in ("a", "b"):
        (tmp_path / d).mkdir()
        cv2.imwrite(str(tmp_path / d / "0.png"), img)
    tar = tmp_path / "x.tar.gz"
    with tarfile.open(tar, "w:gz") as tf:
        tf.add(tmp_path / "a" / "0.png", arcname="a/0.png")
        tf.add(tmp_path / "b" / "0.png", arcname="b/0.png")
    with pytest.raises(ValueError, match="same file name"):
        mod._extract(tar, tmp_path / "out")
