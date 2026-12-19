"""Project 15 -- Deepfake / Face-Swap Frame Detector (Tier 3).

Face crop -> frozen features + head (real vs fake) -> frame-level then
video-level prediction by majority vote. Stretch done: occlusion map showing
where the manipulation evidence lives.
"""
from __future__ import annotations

import os

import cv2
import numpy as np

from cvkit import classical, datasets, dedupe, learn, metrics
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
            Param("drop_duplicates", "boolean", "Drop near-duplicate frames within each class",
                  default=True),
            Param("val_frac", "number", "Validation share of the training block", default=0.2),
            Param("seed", "integer", "Seed", default=0)],
)
def run(max_per_class: int = 1000, frames_per_video: int = 9, detect_faces: bool = True,
        drop_duplicates: bool = True, val_frac: float = 0.2, seed: int = 0) -> Result:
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

    # Duplicate removal runs before the face crop, on the images as distributed:
    # cropping throws away the background that makes two frame grabs of the same
    # shot distinguishable, so hashing afterwards would over-merge.
    # Within class only -- a fake is a real face with one region swapped, so a
    # fake and its source are near-identical on purpose and both labels are
    # right. cross_class_collisions counts those instead of deleting them.
    dup_report = None
    collisions = None
    if drop_duplicates:
        collisions = dedupe.cross_class_collisions(images, labels)
        images, labels, paths, dup_report = dedupe.deduplicate(
            images, labels, paths, within_class=True)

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
    res, out = classifier_result(images, labels, names, source, seed, occlusion_class=fake_class,
                                 val_frac=val_frac)
    if dup_report is not None:
        res.metrics["duplicate_removal"] = {
            k: dup_report[k] for k in ("scope", "max_distance", "n_input", "n_unique",
                                       "n_duplicates", "dropped_by_class")}
        res.metrics["duplicate_removal"]["method"] = "64-bit dHash, Hamming distance"
        if dup_report.get("dropped_examples"):
            res.metrics["duplicate_removal"]["dropped_examples"] = dup_report["dropped_examples"]
    if collisions is not None:
        res.metrics["cross_class_near_identical"] = collisions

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
    # Two classes on skewed data: the brief asks for precision, recall, F1 and
    # ROC-AUC. AUC is the one number here that does not move with the decision
    # threshold, so it separates "cannot tell these apart" from "tells them
    # apart but cuts in the wrong place".
    proba = head.predict_proba(feats[te])
    col = list(head.classes).index(fake_class) if fake_class in head.classes else -1
    fake_scores = proba[:, col]
    res.metrics["binary_fake_vs_real"] = metrics.binary_report(
        y[te], preds, scores=fake_scores, positive=fake_class)
    res.metrics["binary_fake_vs_real"]["positive_class_name"] = names[fake_class]

    # Why it is weak, answered on validation only. The test block is read once,
    # for the headline number; tuning against it would make that number a
    # training score. With val_frac=0 there is no validation block and this is
    # skipped rather than silently falling back to test.
    va = out.get("val_idx")
    if va is not None and len(va):
        v_pred = head.predict(feats[va])
        v_proba = head.predict_proba(feats[va])[:, col]
        v_rep = metrics.binary_report(y[va], v_pred, scores=v_proba, positive=fake_class)
        diag = {"n_val": int(len(va)), "val_report": v_rep}
        # Does the threshold explain the gap, or the features? Sweep the
        # threshold on validation and report the best balanced accuracy it can
        # reach; if that is far above the fitted one, the head is miscalibrated
        # rather than blind.
        best_t, best_bal = 0.5, v_rep["balanced_accuracy"]
        for t in np.linspace(0.05, 0.95, 19):
            p_t = np.where(v_proba >= t, fake_class, real_class)
            bal = metrics.binary_report(y[va], p_t, positive=fake_class)["balanced_accuracy"]
            if bal > best_bal:
                best_t, best_bal = float(t), bal
        diag["best_threshold_on_val"] = round(best_t, 3)
        diag["balanced_accuracy_at_best_threshold"] = round(best_bal, 4)
        diag["threshold_headroom"] = round(best_bal - v_rep["balanced_accuracy"], 4)
        if paths is not None:
            tier_acc = {}
            for k, t_i in enumerate(va):
                if labels[t_i] == fake_class:
                    tier = os.path.basename(paths[t_i]).split("_")[0].lower()
                    tier = tier if tier in DIFFICULTY_TIERS else "unknown"
                    tier_acc.setdefault(tier, []).append(int(v_pred[k] == fake_class))
            diag["val_fake_recall_by_difficulty"] = {
                kk: round(float(np.mean(vv)), 3) for kk, vv in sorted(tier_acc.items())}
        diag["reading"] = (
            "threshold_headroom near 0 means the features, not the cut point, limit this model"
            if diag["threshold_headroom"] < 0.02 else
            "a large headroom means the fitted threshold is off, not the features")
        res.metrics["validation_diagnosis"] = diag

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
    res.metrics["video_level_is_simulated"] = True
    # The vote is a simulation (frames grouped by their true class, not real
    # clips), so it stays out of the headline. ROC-AUC and balanced accuracy go
    # in instead: on a near-balanced two-class set they say whether the model
    # separates the classes at all, whatever the threshold.
    b = res.metrics["binary_fake_vs_real"]
    auc = b.get("roc_auc")
    res.summary += (f" Fake vs real: balanced accuracy {b['balanced_accuracy']:.1%}"
                    + (f", ROC-AUC {auc:.3f}" if auc is not None else ", ROC-AUC n/a") + ".")
    return res
