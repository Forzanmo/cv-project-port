"""Project 15 -- Deepfake / Face-Swap Frame Detector (Tier 3).

Face crop -> frozen features + head (real vs fake) -> frame-level then
video-level prediction by majority vote. Stretch done: occlusion map showing
where the manipulation evidence lives.
"""
from __future__ import annotations

import os

import cv2
import numpy as np

from cvkit import classical, datasets, learn
from cvkit.registry import Param, Result, register

from ._common import classifier_result


# The Yonsei real/fake set names each fake by how hard it is to spot.
DIFFICULTY_TIERS = ("easy", "mid", "hard")


@register(
    id=15, slug="deepfake_detector", title="Deepfake / Face-Swap Frame Detector", tier=3,
    milestone="m3_deep_vision",
    problem="Classify a face frame as real or manipulated, then vote across a video.",
    pipeline="Haar face detection/crop -> frozen features + head -> frame prediction -> majority vote per video",
    stretch="Occlusion map of manipulation evidence",
    needs_dataset="Real-and-fake face crops (data/deepfake/{real,fake}/*.jpg)",
    params=[Param("max_per_class", "integer", "Images per class", default=1000),
            Param("frames_per_video", "integer", "Frames voted per simulated video", default=9),
            Param("detect_faces", "boolean", "Run the Haar face-crop stage", default=True),
            Param("seed", "integer", "Seed", default=0)],
)
def run(max_per_class: int = 1000, frames_per_video: int = 9, detect_faces: bool = True,
        seed: int = 0) -> Result:
    # Loaded larger than the 96x96 the classifier wants, because the Haar cascade
    # needs real resolution to find anything; cropping resizes back down.
    real = datasets.image_folder("deepfake", max_per_class, size=(192, 192), return_paths=True)
    paths = None
    face_rate = None
    if real:
        images, labels, names, paths = real
        source = "real/fake faces (real)"
    else:
        images, labels, names = datasets.synthetic_binary("face", max_per_class, seed)
        source = "synthetic stand-in (real dataset not found)"

    if detect_faces:
        cropped, found_n = [], 0
        for im in images:
            crop, found = classical.crop_largest_face(im, size=(96, 96))
            cropped.append(crop)
            found_n += int(found)
        face_rate = round(found_n / max(len(images), 1), 4)
        images = cropped
    elif real:
        images = [cv2.resize(im, (96, 96), interpolation=cv2.INTER_AREA) for im in images]
    # Which label is "fake" is not a constant: ``image_folder`` sorts class folders
    # alphabetically, so data/deepfake/{fake,real} gives fake = 0, while the
    # synthetic stand-in yields ["real", "fake"] and fake = 1. Hard-coding 1 made
    # the occlusion map and the per-difficulty recall silently describe the *real*
    # images instead. Look the index up from the names.
    fake_class = next((i for i, n in enumerate(names) if "fake" in n.lower()), len(names) - 1)
    real_class = 1 - fake_class if len(names) == 2 else 0
    res, out = classifier_result(images, labels, names, source, seed, occlusion_class=fake_class)

    # video-level vote: group held-out test frames into pseudo-videos of one class
    head, te = out["head"], out["test_idx"]
    feats = out["features"]
    y = np.asarray(labels)
    preds = head.predict(feats[te])
    rng = np.random.default_rng(seed)
    correct_v, n_v = 0, 0
    for cls in sorted(set(int(c) for c in y)):
        idx = [k for k, t in enumerate(te) if y[t] == cls]
        rng.shuffle(idx)
        for s in range(0, len(idx) - frames_per_video + 1, frames_per_video):
            group = preds[idx[s:s + frames_per_video]]
            vote = int(np.bincount(group, minlength=len(names)).argmax())
            correct_v += int(vote == cls)
            n_v += 1
    if paths is not None:
        # The Yonsei set names every fake by how hard it is to spot (easy/mid/hard):
        # accuracy by tier says far more than one flat number.
        tiers = {}
        for k, t in enumerate(te):
            if labels[t] == fake_class:
                tier = os.path.basename(paths[t]).split("_")[0].lower()
                # Only the three tiers the dataset defines count; anything else
                # (a renamed file, a different dataset) is reported as unknown
                # rather than turned into a fake tier name.
                tier = tier if tier in DIFFICULTY_TIERS else "unknown"
                tiers.setdefault(tier, []).append(int(preds[k] == fake_class))
        res.metrics["fake_recall_by_difficulty"] = {k: round(float(np.mean(v)), 3)
                                                    for k, v in sorted(tiers.items())}
    # The Yonsei set is distributed already cropped to the face, so the cascade is
    # a real detector running on a soft target: the rate below is how often it
    # agreed there was a face at all, not detection performance on wild frames.
    res.metrics["fake_class_index"] = int(fake_class)
    res.metrics["real_class_index"] = int(real_class)
    res.metrics["face_crop_stage"] = "Haar frontal-face cascade" if detect_faces else "none (frames used whole)"
    res.metrics["face_detection_rate"] = face_rate
    res.metrics["dataset_pre_cropped"] = bool(real)
    res.metrics["frame_accuracy"] = res.metrics["learned_accuracy"]
    res.metrics["video_level_accuracy"] = round(correct_v / n_v, 4) if n_v else None
    res.metrics["videos_voted"] = n_v
    res.metrics["video_level_definition"] = (
        f"majority vote over groups of {frames_per_video} held-out frames of the same class; "
        "the groups are pseudo-videos, not frames from real video clips")
    res.summary += f" Pseudo-video vote accuracy {res.metrics['video_level_accuracy']}."
    return res
