"""Shared helper for the frozen-features classifier projects (13, 15, 18)."""
from __future__ import annotations

import cv2
import numpy as np

from cvkit import learn, viz
from cvkit.registry import Result


def classifier_result(images, labels, names, source, seed, extra=None, occlusion_class=None,
                      val_frac: float = 0.0):
    """Run baseline-vs-learned, build the confusion plot and an occlusion map.

    ``val_frac`` carves a validation block out of the training data; the test
    block, and therefore every committed accuracy, is unchanged by it.
    """
    out = learn.baseline_vs_learned(images, labels, seed=seed, val_frac=val_frac)
    base, lrn = out["baseline"], out["learned"]
    counts = np.bincount(labels).tolist()
    metrics = {
        "data_source": source, "n_images": len(images), "classes": names,
        "class_counts": counts,
        "baseline_method": base["method"], "baseline_accuracy": round(base["accuracy"], 4),
        "learned_method": lrn["method"], "learned_accuracy": round(lrn["accuracy"], 4),
        "accuracy_delta": out["accuracy_delta"],
        "macro_precision": round(lrn["macro_precision"], 4), "macro_recall": round(lrn["macro_recall"], 4),
        "macro_f1": round(lrn["macro_f1"], 4), "per_class_recall": lrn["per_class"]["recall"],
        "confusion_matrix": lrn["confusion_matrix"], "n_train": out["n_train"], "n_test": out["n_test"],
    }
    if out.get("n_val"):
        metrics["n_val"] = out["n_val"]
        metrics["split_note"] = ("validation carved out of the training block; the test block is "
                                 "the same images as a run without validation")
    if extra:
        metrics.update(extra)

    cm = np.array(lrn["confusion_matrix"])
    cell = 90
    plot = np.full((cell * len(cm) + 60, cell * len(cm) + 60, 3), 30, np.uint8)
    for i in range(len(cm)):
        for j in range(len(cm)):
            v = cm[i, j] / max(cm[i].sum(), 1)
            col = (int(40 + 150 * (1 - v)), int(60 + 160 * v), int(60 + 40 * (1 - v)))
            cv2.rectangle(plot, (60 + j * cell, 60 + i * cell), (60 + (j + 1) * cell - 2, 60 + (i + 1) * cell - 2), col, -1)
            cv2.putText(plot, str(cm[i, j]), (70 + j * cell, 60 + i * cell + cell // 2 + 6),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 0), 2, cv2.LINE_AA)
    cv2.putText(plot, "true \\ pred", (6, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.5, viz.WHITE, 1, cv2.LINE_AA)
    images_out = {"confusion": plot}

    head, te = out["head"], out["test_idx"]
    cls = occlusion_class if occlusion_class is not None else (1 if len(names) > 1 else 0)
    pick = next((int(i) for i in te if labels[int(i)] == cls), int(te[0]))
    sample = images[pick]
    occ = learn.occlusion_map(sample, head, cls, patch=max(8, sample.shape[0] // 6),
                              stride=max(4, sample.shape[0] // 12))
    images_out["occlusion"] = viz.heatmap(occ, size=(sample.shape[1], sample.shape[0]), alpha_on=sample)
    images_out["sample"] = sample if sample.ndim == 3 else cv2.cvtColor(sample, cv2.COLOR_GRAY2BGR)
    frames = [viz.label(plot, "confusion"), viz.label(images_out["occlusion"], "where it looks")]
    metrics["is_real_data"] = "synthetic" not in source
    tag = "" if metrics["is_real_data"] else "[SMOKE TEST on synthetic data, not a result] "
    return Result(metrics=metrics, images=images_out, frames=frames,
                  summary=tag + f"{metrics['baseline_method']}: {metrics['baseline_accuracy']:.1%} -> "
                          f"{metrics['learned_method']}: {metrics['learned_accuracy']:.1%} "
                          f"(delta {metrics['accuracy_delta']:+.1%}); data: {source}."), out
