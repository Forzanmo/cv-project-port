"""Evaluation -- Weeks 11 and 13. Kept in one place so every README quotes the
same definitions."""

from __future__ import annotations

import numpy as np


def iou(pred: np.ndarray, truth: np.ndarray) -> float:
    p, t = pred.astype(bool), truth.astype(bool)
    union = np.logical_or(p, t).sum()
    return float(np.logical_and(p, t).sum() / union) if union else 1.0


def dice(pred: np.ndarray, truth: np.ndarray) -> float:
    p, t = pred.astype(bool), truth.astype(bool)
    total = p.sum() + t.sum()
    return float(2 * np.logical_and(p, t).sum() / total) if total else 1.0


def confusion(y_true, y_pred, n_classes: int | None = None) -> np.ndarray:
    y_true, y_pred = np.asarray(y_true), np.asarray(y_pred)
    n = n_classes or int(max(y_true.max(), y_pred.max()) + 1)
    cm = np.zeros((n, n), np.int64)
    for t, p in zip(y_true, y_pred):
        cm[int(t), int(p)] += 1
    return cm


def classification_report(y_true, y_pred, n_classes: int | None = None) -> dict:
    """Accuracy plus per-class and macro precision/recall/F1.

    Medical and deepfake data are imbalanced, so accuracy alone is misleading --
    the briefs for projects 15 and 18 both ask for precision and recall.
    """
    cm = confusion(y_true, y_pred, n_classes)
    tp = np.diag(cm).astype(float)
    precision = tp / np.maximum(cm.sum(axis=0), 1)
    recall = tp / np.maximum(cm.sum(axis=1), 1)
    f1 = 2 * precision * recall / np.maximum(precision + recall, 1e-9)
    return {
        "accuracy": float(tp.sum() / max(cm.sum(), 1)),
        "macro_precision": float(precision.mean()),
        "macro_recall": float(recall.mean()),
        "macro_f1": float(f1.mean()),
        "per_class": {"precision": precision.round(4).tolist(),
                      "recall": recall.round(4).tolist(),
                      "f1": f1.round(4).tolist()},
        "confusion_matrix": cm.tolist(),
    }


def counting_error(predicted: int, actual: int) -> dict:
    err = abs(predicted - actual)
    return {"predicted": int(predicted), "actual": int(actual),
            "abs_error": int(err),
            "pct_error": round(100.0 * err / max(actual, 1), 2)}


def mae(pred, truth) -> float:
    return float(np.mean(np.abs(np.asarray(pred, float) - np.asarray(truth, float))))


def rmse(pred, truth) -> float:
    d = np.asarray(pred, float) - np.asarray(truth, float)
    return float(np.sqrt(np.mean(d ** 2)))
