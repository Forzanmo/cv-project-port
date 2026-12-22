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

from cvkit import datasets, learn, metrics
from cvkit.registry import Param, Result, register

from ._common import classifier_result

USE_LIMITATION = ("Research and educational use only; not a medical device and not validated for clinical "
                  "screening or diagnosis.")


def majority_baseline(labels, test_idx):
    """Accuracy of always predicting the most common class, measured on the SAME
    held-out test images the learned model is scored on.

    An earlier version took the class share over the whole sampled pool instead,
    which made a model that was below the baseline on its own test set look above
    it (RetinaMNIST: 72.0% learned vs 70.2% pool share, but 74.7% on the test set)."""
    y = np.asarray(labels)[np.asarray(test_idx, dtype=int)]
    if y.size == 0:
        return 0.0, None
    counts = np.bincount(y)
    return float(counts.max() / y.size), int(counts.argmax())


def tuned_arm(features, labels, train_idx, test_idx, backbone, grades=None, seed=0):
    """Linear head with penalty and threshold chosen on the training images, scored once on test."""
    y, tr, te = np.asarray(labels), np.asarray(train_idx, int), np.asarray(test_idx, int)
    head, threshold, how = learn.fit_tuned_head(features[tr], y[tr], positive=1, backbone=backbone, seed=seed)
    p = head.predict_proba(features[te])[:, head.classes.index(1)]
    pred = (p >= threshold).astype(int)
    rep = metrics.binary_report(y[te], pred, scores=p)
    rep["pr_auc"] = round(metrics.average_precision(y[te], p), 4)
    rep["brier_score"] = round(float(np.mean((p - y[te]) ** 2)), 4)
    rep["always_normal_accuracy"] = round(float((y[te] == 0).mean()), 4)
    rep["n_test"] = int(len(te))
    if grades is not None:
        g = np.asarray(grades)[te]
        rep["correct_pct_by_grade"] = {str(int(v)): {"n_test": int((g == v).sum()),
                                                     "correct_pct": round(100 * float((pred[g == v] == int(v > 0)).mean()), 1)}
                                       for v in np.unique(g)}
    return {**rep, "selection": how}


@register(
    id=18, slug="medical_screening", title="Medical Imaging Screening Classifier", tier=3,
    milestone="m3_deep_vision",
    problem="Classify normal vs abnormal medical images with honest imbalance reporting.",
    pipeline="frozen backbone + head -> confusion matrix, precision/recall -> occlusion map",
    stretch="Stratify results by severity grade",
    needs_dataset="MedMNIST pneumoniamnist (pip install medmnist) or data/medical/{normal,abnormal}",
    params=[Param("flag", "string", "MedMNIST dataset flag", default="pneumoniamnist"),
            Param("max_n", "integer", "Images to use", default=500),
            Param("abnormal_fraction", "number", "Keep this fraction abnormal (imbalance)", default=0.3),
            Param("stratify", "boolean", "Report by severity grade (uses RetinaMNIST when available)", default=True),
            Param("seed", "integer", "Seed", default=0)],
)
def run(flag="pneumoniamnist", max_n=500, abnormal_fraction=0.3, stratify=True, seed=0) -> Result:
    rng = np.random.default_rng(seed)
    grades, grade_names = None, None
    real = None
    if stratify:
        # Severity stretch goal: RetinaMNIST has five grades; abnormal = grade > 0.
        # Ask for more than ``max_n``: the imbalance step below throws most of the
        # abnormal images away, and the severity table needs enough left per grade
        # to be worth reading.
        g = datasets.medmnist_graded("retinamnist", max_n * 4)
        if g:
            images, grades, grade_names = g
            labels = [int(v > 0) for v in grades]
            names, source = ["no retinopathy", "retinopathy"], "retinamnist (real, 5 grades)"
            real = True
    if not real:
        real = datasets.medmnist_set(flag, max_n) or datasets.image_folder("medical", max_n // 2, (64, 64))
        if real:
            images, labels, names = real
            source = f"{flag} (real)"
            grades = None
        else:
            # Synthetic stand-in with graded severity so the stratified report is exercised in CI.
            images, labels, grades = [], [], []
            for c in range(4):
                for i in range(max_n // 8):
                    sev = [0, 0.5, 1.0, 1.8][c]
                    images.append(datasets.synth.xray_patch(abnormal=c > 0, seed=seed * 9973 + c * 1000 + i,
                                                            severity=sev or 1.0))
                    labels.append(int(c > 0))
                    grades.append(c)
            names, grade_names = ["normal", "pneumonia"], ["normal", "mild", "moderate", "severe"]
            source = "synthetic stand-in (real dataset not found)"
    # force the imbalance the brief warns about
    idx0 = [i for i, l in enumerate(labels) if l == 0]
    idx1 = [i for i, l in enumerate(labels) if l == 1]
    k1 = int(len(idx0) * abnormal_fraction / (1 - abnormal_fraction))
    idx1 = list(rng.permutation(idx1)[:max(k1, 10)])
    keep = sorted(idx0 + idx1)
    images = [images[i] for i in keep]
    labels = [labels[i] for i in keep]
    grades = [grades[i] for i in keep] if grades is not None else None
    res, out = classifier_result(images, labels, names, source, seed, occlusion_class=1)

    cm = np.array(res.metrics["confusion_matrix"])
    tn, fp, fn, tp = (cm[0, 0], cm[0, 1], cm[1, 0], cm[1, 1]) if cm.shape == (2, 2) else (0, 0, 0, 0)
    majority, majority_class = majority_baseline(labels, out["test_idx"])
    pool_share = max(res.metrics["class_counts"]) / sum(res.metrics["class_counts"])
    prec = tp / max(tp + fp, 1)
    rec = tp / max(tp + fn, 1)
    test_counts = np.bincount(np.asarray(labels)[np.asarray(out["test_idx"], dtype=int)], minlength=2).tolist()
    res.metrics.update({
        "abnormal_recall_sensitivity": round(float(tp / max(tp + fn, 1)), 4),
        "normal_recall_specificity": round(float(tn / max(tn + fp, 1)), 4),
        "abnormal_precision": round(float(tp / max(tp + fp, 1)), 4),
        "abnormal_f1": round(float(2 * prec * rec / max(prec + rec, 1e-9)), 4),
        "test_class_counts": test_counts,
        "always_predict_normal_accuracy": round(majority, 4),
        "always_predict_normal_definition": "majority-class accuracy on the held-out test set",
        "majority_class": majority_class,
        "majority_share_of_whole_pool": round(pool_share, 4),
        "use_limitation": USE_LIMITATION,
        "beats_majority_baseline": bool(res.metrics["learned_accuracy"] > round(majority, 4)),
    })
    if grades is not None:
        # Stretch goal: results stratified by severity, not just normal/abnormal.
        te = out["test_idx"]
        pred = out["head"].predict(out["features"][te])
        g = np.asarray(grades)[te]
        by = {}
        for level in sorted(set(g.tolist())):
            sel = g == level
            name = grade_names[level] if level < len(grade_names) else str(level)
            # grade 0 is judged by how often it is called normal, every other grade by how often it is caught
            hit = (pred[sel] == 0) if level == 0 else (pred[sel] == 1)
            by[f"{level}: {name}"] = {"n_test": int(sel.sum()), "correct_pct": round(100 * float(hit.mean()), 1)}
        res.metrics["by_severity"] = by
    if min(np.bincount(np.asarray(labels)[out["train_idx"]], minlength=2)) >= 5:    # five folds need five of each
        used = out["head"].backbone
        res.metrics["tuned"] = tuned_arm(out["features"], labels, out["train_idx"], out["test_idx"], used, grades, seed)
    if grades is not None and res.metrics["is_real_data"]:
        # RetinaMNIST's published split at its natural class balance, for comparison outside this repo.
        dev = datasets.medmnist_graded("retinamnist", 10**6, splits=("train", "val"))
        test = datasets.medmnist_graded("retinamnist", 10**6, splits=("test",))
        if dev and test:
            feats, used = learn.extract_features(dev[0] + test[0])
            g_all, n_dev = dev[1] + test[1], len(dev[0])
            res.metrics["tuned_official_split"] = tuned_arm(
                feats, [int(v > 0) for v in g_all], range(n_dev), range(n_dev, len(g_all)), used, g_all, seed)
    sens, spec = res.metrics["abnormal_recall_sensitivity"], res.metrics["normal_recall_specificity"]
    res.metrics["balanced_accuracy"] = round((sens + spec) / 2, 4)
    # On skewed data plain accuracy flatters; the baseline and the per-class
    # rates lead, and the baseline-vs-learned line follows.
    tag = "[SMOKE TEST on synthetic data, not a result] "
    body = res.summary[len(tag):] if res.summary.startswith(tag) else res.summary
    head = (f"Always-normal baseline {majority:.1%} vs learned {res.metrics['learned_accuracy']:.1%} "
            f"on the same test set; balanced accuracy {res.metrics['balanced_accuracy']:.1%}, "
            f"sensitivity {sens:.1%}, specificity {spec:.1%}. ")
    res.summary = (tag if res.summary.startswith(tag) else "") + head + body + f" {USE_LIMITATION}"
    return res
