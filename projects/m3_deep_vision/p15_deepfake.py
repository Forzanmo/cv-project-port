"""Project 15 -- Deepfake / Face-Swap Frame Detector (Tier 3).

Face crop -> frozen features + head (real vs fake) -> frame-level then
video-level prediction by majority vote. Stretch done: occlusion map showing
where the manipulation evidence lives.
"""
from __future__ import annotations

import os

import numpy as np

from cvkit import datasets, learn
from cvkit.registry import Param, Result, register

from ._common import classifier_result


@register(
    id=15, slug="deepfake_detector", title="Deepfake / Face-Swap Frame Detector", tier=3,
    milestone="m3_deep_vision",
    problem="Classify a face frame as real or manipulated, then vote across a video.",
    pipeline="face crop -> frozen features + head -> frame prediction -> majority vote per video",
    stretch="Occlusion map of manipulation evidence",
    needs_dataset="Real-and-fake face crops (data/deepfake/{real,fake}/*.jpg)",
    params=[Param("max_per_class", "integer", "Images per class", default=1000),
            Param("frames_per_video", "integer", "Frames voted per simulated video", default=9),
            Param("seed", "integer", "Seed", default=0)],
)
def run(max_per_class: int = 1000, frames_per_video: int = 9, seed: int = 0) -> Result:
    real = datasets.image_folder("deepfake", max_per_class, size=(96, 96), return_paths=True)
    paths = None
    if real:
        images, labels, names, paths = real
        source = "real/fake faces (real)"
    else:
        images, labels, names = datasets.synthetic_binary("face", max_per_class, seed)
        source = "synthetic stand-in (real dataset not found)"
    res, out = classifier_result(images, labels, names, source, seed, occlusion_class=1)

    # video-level vote: group held-out test frames into pseudo-videos of one class
    head, te = out["head"], out["test_idx"]
    feats = out["features"]
    y = np.asarray(labels)
    preds = head.predict(feats[te])
    rng = np.random.default_rng(seed)
    correct_v, n_v = 0, 0
    for cls in (0, 1):
        idx = [k for k, t in enumerate(te) if y[t] == cls]
        rng.shuffle(idx)
        for s in range(0, len(idx) - frames_per_video + 1, frames_per_video):
            group = preds[idx[s:s + frames_per_video]]
            vote = int(np.bincount(group, minlength=2).argmax())
            correct_v += int(vote == cls)
            n_v += 1
    if paths is not None:
        # The Yonsei set names every fake by how hard it is to spot (easy/mid/hard):
        # accuracy by tier says far more than one flat number.
        tiers = {}
        for k, t in enumerate(te):
            if labels[t] == 1:
                tier = os.path.basename(paths[t]).split("_")[0]
                tiers.setdefault(tier, []).append(int(preds[k] == 1))
        res.metrics["fake_recall_by_difficulty"] = {k: round(float(np.mean(v)), 3) for k, v in tiers.items()}
    res.metrics["frame_accuracy"] = res.metrics["learned_accuracy"]
    res.metrics["video_level_accuracy"] = round(correct_v / n_v, 4) if n_v else None
    res.metrics["videos_voted"] = n_v
    res.summary += f" Video-level vote accuracy {res.metrics['video_level_accuracy']}."
    return res
