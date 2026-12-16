"""Project 18 -- Medical Imaging Screening Classifier (Tier 3).

Frozen backbone + head, confusion matrix and precision/recall under class
imbalance, occlusion-map interpretability. Uses MedMNIST (auto-download, ~4 MB)
when available, then data/medical, then a synthetic stand-in.

Class imbalance is *deliberate* here: pneumonia screening data is skewed, and a
model that says "normal" every time scores well on accuracy and is useless. The
reported recall on the abnormal class is the number that matters.
"""
from __future__ import annotations

import numpy as np

from cvkit import datasets
from cvkit.registry import Param, Result, register

from ._common import classifier_result


@register(
    id=18, slug="medical_screening", title="Medical Imaging Screening Classifier", tier=3,
    milestone="m3_deep_vision",
    problem="Classify normal vs abnormal medical images with honest imbalance reporting.",
    pipeline="frozen backbone + head -> confusion matrix, precision/recall -> occlusion map",
    stretch="Stratify results by a second variable",
    needs_dataset="MedMNIST pneumoniamnist (pip install medmnist) or data/medical/{normal,abnormal}",
    params=[Param("flag", "string", "MedMNIST dataset flag", default="pneumoniamnist"),
            Param("max_n", "integer", "Images to use", default=500),
            Param("abnormal_fraction", "number", "Keep this fraction abnormal (imbalance)", default=0.3),
            Param("seed", "integer", "Seed", default=0)],
)
def run(flag="pneumoniamnist", max_n=500, abnormal_fraction=0.3, seed=0) -> Result:
    real = datasets.medmnist_set(flag, max_n) or datasets.image_folder("medical", max_n // 2, (64, 64))
    if real:
        images, labels, names = real
        source = f"{flag} (real)" if datasets.medmnist_set.__name__ and datasets.DATA.exists() else "medical (real)"
    else:
        images, labels, names = datasets.synthetic_binary("xray", max_n // 2, seed)
        source = "synthetic stand-in (real dataset not found)"
    # force the imbalance the brief warns about
    rng = np.random.default_rng(seed)
    idx0 = [i for i, l in enumerate(labels) if l == 0]
    idx1 = [i for i, l in enumerate(labels) if l == 1]
    k1 = int(len(idx0) * abnormal_fraction / (1 - abnormal_fraction))
    idx1 = list(rng.permutation(idx1)[:max(k1, 10)])
    keep = sorted(idx0 + idx1)
    images = [images[i] for i in keep]
    labels = [labels[i] for i in keep]
    res, _ = classifier_result(images, labels, names, source, seed, occlusion_class=1)

    cm = np.array(res.metrics["confusion_matrix"])
    tn, fp, fn, tp = (cm[0, 0], cm[0, 1], cm[1, 0], cm[1, 1]) if cm.shape == (2, 2) else (0, 0, 0, 0)
    majority = max(res.metrics["class_counts"]) / sum(res.metrics["class_counts"])
    res.metrics.update({
        "abnormal_recall_sensitivity": round(float(tp / max(tp + fn, 1)), 4),
        "normal_recall_specificity": round(float(tn / max(tn + fp, 1)), 4),
        "abnormal_precision": round(float(tp / max(tp + fp, 1)), 4),
        "always_predict_normal_accuracy": round(majority, 4),
        "beats_majority_baseline": bool(res.metrics["learned_accuracy"] > majority),
    })
    res.summary += (f" Sensitivity {res.metrics['abnormal_recall_sensitivity']:.1%} "
                    f"vs a 'always normal' accuracy of {majority:.1%}.")
    return res
