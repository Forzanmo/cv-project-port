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


def roc_auc(y_true, scores, positive: int = 1) -> float:
    """Area under the ROC curve, computed from ranks (the Mann-Whitney form).

    Ties get their average rank, so a model that returns the same score for
    every image scores 0.5 rather than accidentally 0 or 1. Returns ``nan``
    when one of the two classes is absent -- AUC is undefined there, and
    reporting 0.5 would read as "no better than chance" instead of "not
    measurable".
    """
    y = (np.asarray(y_true) == positive).astype(int)
    s = np.asarray(scores, dtype=float)
    n_pos, n_neg = int(y.sum()), int((1 - y).sum())
    if n_pos == 0 or n_neg == 0:
        return float("nan")
    order = np.argsort(s, kind="mergesort")
    ranks = np.empty(len(s), dtype=float)
    ranks[order] = np.arange(1, len(s) + 1, dtype=float)
    # average the ranks inside each tied group
    s_sorted = s[order]
    start = 0
    for i in range(1, len(s) + 1):
        if i == len(s) or s_sorted[i] != s_sorted[start]:
            if i - start > 1:
                ranks[order[start:i]] = ranks[order[start:i]].mean()
            start = i
    return float((ranks[y == 1].sum() - n_pos * (n_pos + 1) / 2) / (n_pos * n_neg))


def average_precision(y_true, scores, positive: int = 1) -> float:
    """Area under the precision-recall curve (average precision); nan without positives."""
    y = (np.asarray(y_true) == positive).astype(int)
    if y.sum() == 0:
        return float("nan")
    from sklearn.metrics import average_precision_score
    return float(average_precision_score(y, np.asarray(scores, float)))


def binary_report(y_true, y_pred, scores=None, positive: int = 1) -> dict:
    """Full two-class report: the clinical names alongside the ML ones.

    Projects 15 and 18 are both two-class problems on skewed data, and their
    briefs ask for sensitivity and specificity by name. These are the same
    quantities as recall on each class; both names are reported so the README
    and the metrics file cannot drift apart. ``scores`` are the positive-class
    probabilities; pass them to get ROC-AUC, which -- unlike accuracy -- does
    not move when the decision threshold does.
    """
    y = (np.asarray(y_true) == positive).astype(int)
    p = (np.asarray(y_pred) == positive).astype(int)
    tp = int(((y == 1) & (p == 1)).sum())
    tn = int(((y == 0) & (p == 0)).sum())
    fp = int(((y == 0) & (p == 1)).sum())
    fn = int(((y == 1) & (p == 0)).sum())
    sens = tp / max(tp + fn, 1)           # recall of the positive class
    spec = tn / max(tn + fp, 1)           # recall of the negative class
    ppv = tp / max(tp + fp, 1)            # precision of the positive class
    npv = tn / max(tn + fn, 1)
    out = {
        "positive_class": int(positive),
        "tp": tp, "tn": tn, "fp": fp, "fn": fn,
        "accuracy": round((tp + tn) / max(tp + tn + fp + fn, 1), 4),
        "sensitivity_recall": round(sens, 4),
        "specificity": round(spec, 4),
        "precision_ppv": round(ppv, 4),
        "npv": round(npv, 4),
        "f1": round(2 * ppv * sens / max(ppv + sens, 1e-9), 4),
        "balanced_accuracy": round((sens + spec) / 2, 4),
    }
    if scores is not None:
        auc = roc_auc(y_true, scores, positive)
        out["roc_auc"] = None if np.isnan(auc) else round(auc, 4)
    return out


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
