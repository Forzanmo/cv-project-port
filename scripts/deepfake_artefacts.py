"""Project 15: do artefact features or full-resolution CNN features beat the baseline?

The project's own split is reused (same images, same duplicate removal, same test
block). Arms are compared by five-fold cross-validation on the training and
validation images; one arm is chosen there and only that arm is scored on test.

A check that has to come first: every real photo in this dataset uses one JPEG
quantization table, but a quarter of the fakes use others. Features read from the raw
files can therefore tell the classes apart by file format. So every arm is also scored
against only the fakes that share the real photos' table, selection uses that score,
and only arms computed after ``forensics.harmonise`` (same resample, same re-encode for
every image) are eligible.

    python scripts/deepfake_artefacts.py

writes ``reports/P15_ARTEFACTS.json``. Features are cached in ``outputs/`` (git-ignored)
under a key made from the feature code and the image list.
"""
import hashlib
import json
import os
import platform
import subprocess
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
OUT = ROOT / "reports" / "P15_ARTEFACTS.json"
ALPHAS = (1.0, 100.0, 300.0, 1000.0, 10000.0)
REAL_TABLE = "(406, 724)"


def one_image(path):
    import cv2

    from cvkit import forensics as F
    cv2.setNumThreads(1)
    im = cv2.imread(path)
    raw = cv2.resize(im, (F.SIDE, F.SIDE), interpolation=cv2.INTER_AREA) if im.shape[0] < F.SIDE else im
    return F.artefact_features(raw), F.artefact_features(F.harmonise(im)), str(F.quant_signature(path))


def features(paths):
    """Every arm's feature matrix, plus each file's original JPEG table."""
    import cv2

    from cvkit import forensics as F
    from cvkit import learn
    key = hashlib.sha256((ROOT / "cvkit/forensics.py").read_bytes().replace(b"\r\n", b"\n")
                         + "\n".join(os.path.basename(p) for p in paths).encode()).hexdigest()[:16]
    cache = ROOT / "outputs" / f"p15_features_{key}.npz"
    if not cache.exists():
        with ProcessPoolExecutor(6) as ex:
            rows = list(ex.map(one_image, paths, chunksize=16))
        faces = [F.harmonise(cv2.imread(p)) for p in paths]
        half = F.SIDE // 2
        d = {f"{name}_{g}": np.array([r[k][g] for r in rows])
             for k, name in ((0, "raw"), (1, "har")) for g in F.GROUPS}
        d["cnn_full"] = learn.torch_features(faces)
        d["cnn_tiles"] = np.hstack([learn.torch_features([f[y:y + half, x:x + half] for f in faces])
                                    for y in (0, half) for x in (0, half)])
        cache.parent.mkdir(exist_ok=True)
        np.savez(cache, q=np.array([r[2] for r in rows]), **d)
    d = dict(np.load(cache))
    raw = np.hstack([d[f"raw_{g}"] for g in F.GROUPS])
    har = np.hstack([d[f"har_{g}"] for g in F.GROUPS])
    arms = {"artefact features, raw files": (raw, False),
            "artefact features, re-encoded": (har, True),
            "frozen MobileNetV3, whole face": (d["cnn_full"], True),
            "frozen MobileNetV3, four full-resolution tiles": (d["cnn_tiles"], True),
            "artefact features + whole-face MobileNetV3": (np.hstack([har, d["cnn_full"]]), True),
            "artefact features + tile MobileNetV3": (np.hstack([har, d["cnn_tiles"]]), True)}
    return arms, d["q"]


def main():
    os.environ.setdefault("CVKIT_BACKBONE_STRICT", "1")
    import sklearn
    import torch
    from sklearn.linear_model import LogisticRegression  # noqa: F401 - fail early if missing

    from cvkit import datasets, dedupe, learn, metrics
    from projects.m3_deep_vision.p15_deepfake import DIFFICULTY_TIERS
    started = time.time()
    got = datasets.image_folder("deepfake", 1000, size=(192, 192), return_paths=True)
    if got is None:
        raise SystemExit("data/deepfake/{real,fake} not found; see docs/DATASET_REGISTER.md")
    images, labels, names, paths = got
    images, labels, paths, _ = dedupe.deduplicate(images, labels, paths, within_class=True)
    fake = next(i for i, n in enumerate(names) if "fake" in n.lower())
    y = (np.asarray(labels) == fake).astype(int)
    tr, va, te = learn.split3(len(y), 0.3, 0.2, 0)          # the split project 15 reports on
    dev = np.concatenate([tr, va])
    arms, tables = features(paths)
    same = (y == 0) | (tables == REAL_TABLE)

    rows, heads = [], {}
    for name, (X, eligible) in arms.items():
        head, threshold, how = learn.fit_tuned_head(X[dev], y[dev], positive=1, backbone=name, alphas=ALPHAS,
                                                    return_scores=True)
        oof = how.pop("oof_scores")
        s = same[dev]
        rows.append({"arm": name, "eligible": eligible, "n_features": int(X.shape[1]), **how,
                     "cv_roc_auc": round(metrics.roc_auc(y[dev], oof), 4),
                     "cv_roc_auc_same_jpeg_table": round(metrics.roc_auc(y[dev][s], oof[s]), 4)})
        heads[name] = (head, threshold)
        print(rows[-1]["arm"], rows[-1]["cv_roc_auc"], rows[-1]["cv_roc_auc_same_jpeg_table"], flush=True)
    chosen = max((r for r in rows if r["eligible"]), key=lambda r: r["cv_roc_auc_same_jpeg_table"])["arm"]

    head, threshold = heads[chosen]
    p = head.predict_proba(arms[chosen][0][te])[:, 1]
    pred = (p >= threshold).astype(int)
    test = metrics.binary_report(y[te], pred, scores=p)
    test["n_test"] = int(len(te))
    s = same[te]
    test["same_jpeg_table_only"] = metrics.binary_report(y[te][s], pred[s], scores=p[s])
    rng = np.random.default_rng(0)
    boots = []
    for _ in range(1000):
        b = rng.integers(0, len(te), len(te))
        boots.append(metrics.binary_report(y[te][b], pred[b], scores=p[b]))
    for k in ("balanced_accuracy", "roc_auc"):
        lo, hi = np.percentile([b[k] for b in boots], [2.5, 97.5])
        test[f"{k}_95ci"] = [round(float(lo), 4), round(float(hi), 4)]
    tier = np.array([os.path.basename(paths[i]).split("_")[0] for i in te])
    test["fake_recall_by_difficulty"] = {t: {"n": int((tier == t).sum()), "recall": round(float(pred[tier == t].mean()), 3)}
                                         for t in DIFFICULTY_TIERS if (tier == t).any()}
    counts = {t: {"real": int(((tables == t) & (y == 0)).sum()), "fake": int(((tables == t) & (y == 1)).sum())}
              for t in sorted(set(tables))}
    result = {
        "generated_utc": time.strftime("%Y-%m-%d %H:%M UTC", time.gmtime()),
        "commit": subprocess.run(["git", "rev-parse", "HEAD"], cwd=ROOT, capture_output=True, text=True).stdout.strip(),
        "data": "Yonsei real-and-fake faces: edited photographs, not video face swaps",
        "seed": 0, "n_dev": int(len(dev)), "n_test": int(len(te)), "device": "cpu",
        "versions": {"python": platform.python_version(), "torch": torch.__version__, "scikit-learn": sklearn.__version__},
        "jpeg_quantization_tables": counts,
        "jpeg_finding": "all real photos share one table; fakes saved with other tables can be spotted by file format",
        "arms_cross_validated_on_dev": rows, "chosen_arm": chosen,
        "chosen_by": "highest cross-validated ROC-AUC on same-table images, among arms computed after re-encoding",
        "threshold": threshold, "test": test, "seconds": round(time.time() - started, 1)}
    OUT.write_text(json.dumps(result, indent=1), encoding="utf-8")
    print("chosen:", chosen)
    print(json.dumps(test, indent=1))
    return result


if __name__ == "__main__":
    main()
