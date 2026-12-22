"""The learned half: frozen features + a light head, plus interpretability.

Why there is no training loop in this repo
------------------------------------------
Every Tier-3 brief asks for "frozen pretrained backbone + new head" and a
comparison against a classical baseline. Fine-tuning is not required by any of
them. So instead of a training loop, each learned project:

  1. extracts features **once** per image (``extract_features``),
  2. fits a linear head on those features (``fit_head``),
  3. reports classical-vs-learned accuracy side by side.

That is minutes on a CPU rather than hours on a GPU, it is deterministic, and it
means CI can retrain every classifier from scratch on every push -- which is what
makes the scoreboard numbers trustworthy instead of copied by hand into a README.

Two feature extractors, chosen by ``CVKIT_BACKBONE``:
  ``classical`` (default) colour histograms + LBP texture + HOG edges. No torch,
                installs in seconds, and is the Week-11 baseline the briefs want.
  ``torch``     a frozen ImageNet backbone via timm. Better accuracy, used when
                available; the scoreboard records which one produced each number.
"""

from __future__ import annotations

import os
import sys
import warnings
from dataclasses import dataclass
from typing import Iterable, Sequence

import cv2
import numpy as np

BACKBONE = os.environ.get("CVKIT_BACKBONE", "classical")
# With CVKIT_BACKBONE_STRICT=1 a missing or broken torch path raises instead of
# quietly falling back to classical features. Without it a fallback still prints
# the real exception to stderr -- the silent version of this cost a whole
# afternoon of wondering why "learned" numbers never moved.
STRICT = os.environ.get("CVKIT_BACKBONE_STRICT", "") not in ("", "0", "false", "False")
_TORCH_MODEL = None
_FALLBACK_REASON = None


# --------------------------------------------------------------------------- #
# Features
# --------------------------------------------------------------------------- #

def colour_histogram(bgr: np.ndarray, bins: int = 8) -> np.ndarray:
    hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV) if bgr.ndim == 3 else \
        cv2.cvtColor(cv2.cvtColor(bgr, cv2.COLOR_GRAY2BGR), cv2.COLOR_BGR2HSV)
    hist = cv2.calcHist([hsv], [0, 1, 2], None, [bins] * 3, [0, 180, 0, 256, 0, 256])
    hist = cv2.normalize(hist, hist).flatten()
    return hist.astype(np.float32)


def lbp_histogram(img: np.ndarray, points: int = 8, radius: int = 1) -> np.ndarray:
    from skimage.feature import local_binary_pattern

    gray = img if img.ndim == 2 else cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    codes = local_binary_pattern(gray, points, radius, method="uniform")
    hist, _ = np.histogram(codes, bins=points + 2, range=(0, points + 2), density=True)
    return hist.astype(np.float32)


def hog_descriptor(img: np.ndarray, size=(64, 64)) -> np.ndarray:
    from skimage.feature import hog

    gray = img if img.ndim == 2 else cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    gray = cv2.resize(gray, size, interpolation=cv2.INTER_AREA)
    return hog(gray, orientations=9, pixels_per_cell=(8, 8),
               cells_per_block=(2, 2), feature_vector=True).astype(np.float32)


def classical_features(img: np.ndarray) -> np.ndarray:
    """Colour + texture + shape. The Week-11 baseline, used by every Tier-3 project."""
    img3 = img if img.ndim == 3 else cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)
    return np.concatenate([colour_histogram(img3), lbp_histogram(img3), hog_descriptor(img3)])


def torch_device():
    """The device the frozen backbone runs on.

    ``CVKIT_DEVICE`` overrides; otherwise CUDA is used when the installed torch
    was built for it and a GPU answers. Feature extraction is the same arithmetic
    either way -- this only decides where it runs -- so a result does not depend
    on which machine produced it beyond float ordering. The device is recorded in
    the provenance of every run for that reason.
    """
    import torch

    want = os.environ.get("CVKIT_DEVICE", "").strip().lower()
    if want:
        return torch.device(want)
    try:
        if torch.cuda.is_available():
            return torch.device("cuda")
    except Exception:                                  # noqa: BLE001 - a broken driver is not fatal
        pass
    return torch.device("cpu")


def _torch_backbone():
    global _TORCH_MODEL
    if _TORCH_MODEL is None:
        import timm
        import torch

        # TF32 off by default. On an Ampere GPU torch would otherwise run these
        # convolutions in 19-bit mantissa mode, which moved features by up to
        # 1.1e-2 (3.6% of their scale) against the same model on CPU and flipped
        # 2.6% of held-out predictions -- enough to make a local GPU rerun
        # disagree with the committed CI numbers for no reason anyone could see.
        # With it off the two agree to 3.2e-5, which is ordinary float32
        # reassociation, and it measured *faster* here besides. Set
        # CVKIT_TF32=1 to trade that back for speed on a larger job.
        allow_tf32 = os.environ.get("CVKIT_TF32", "") not in ("", "0", "false", "False")
        try:
            torch.backends.cudnn.allow_tf32 = allow_tf32
            torch.backends.cuda.matmul.allow_tf32 = allow_tf32
        except Exception:                              # noqa: BLE001 - older/CPU-only torch
            pass
        model = timm.create_model("mobilenetv3_small_100", pretrained=True, num_classes=0)
        model.eval()
        torch.set_grad_enabled(False)
        _TORCH_MODEL = model.to(torch_device())
    return _TORCH_MODEL


def torch_features(images: Sequence[np.ndarray], batch: int = 32) -> np.ndarray:
    import torch

    model = _torch_backbone()
    device = torch_device()
    mean = np.array([0.485, 0.456, 0.406], np.float32)
    std = np.array([0.229, 0.224, 0.225], np.float32)
    out = []
    for i in range(0, len(images), batch):
        chunk = []
        for img in images[i:i + batch]:
            img3 = img if img.ndim == 3 else cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)
            rgb = cv2.cvtColor(cv2.resize(img3, (224, 224)), cv2.COLOR_BGR2RGB)
            chunk.append(((rgb.astype(np.float32) / 255.0 - mean) / std).transpose(2, 0, 1))
        feats = model(torch.from_numpy(np.stack(chunk)).to(device))
        out.append(feats.detach().cpu().numpy())
    return np.concatenate(out).astype(np.float32)


def extract_features(images: Sequence[np.ndarray], backbone: str | None = None):
    """Returns ``(features, backbone_actually_used)``.

    Falls back to classical features if torch or timm is missing, and says so,
    so a run never fails because of an optional dependency.
    """
    global _FALLBACK_REASON
    backbone = backbone or BACKBONE
    if backbone == "torch":
        try:
            return torch_features(images), "mobilenetv3_small_100 (frozen, ImageNet)"
        except Exception as exc:                       # noqa: BLE001 - reported, not swallowed
            if STRICT:
                raise RuntimeError(
                    "CVKIT_BACKBONE=torch was requested but the torch path failed. "
                    "Install requirements-torch.txt and check network access for the "
                    f"first weight download. Original error: {exc!r}") from exc
            if _FALLBACK_REASON != repr(exc):
                _FALLBACK_REASON = repr(exc)
                print(f"[cvkit.learn] torch backbone unavailable, using classical features: {exc!r}",
                      file=sys.stderr)
            backbone = "classical"
    return (np.stack([classical_features(im) for im in images]),
            "classical colour+LBP+HOG")


# --------------------------------------------------------------------------- #
# Heads
# --------------------------------------------------------------------------- #

@dataclass
class Head:
    model: object
    scaler: object
    classes: list
    backbone: str

    def predict(self, features: np.ndarray) -> np.ndarray:
        return self.model.predict(self.scaler.transform(features))

    def predict_proba(self, features: np.ndarray) -> np.ndarray:
        return self.model.predict_proba(self.scaler.transform(features))

    def predict_image(self, img: np.ndarray):
        feats, _ = extract_features([img], self.backbone_key)
        return int(self.predict(feats)[0])

    @property
    def backbone_key(self) -> str:
        return "torch" if "mobilenet" in self.backbone else "classical"


def fit_head(features: np.ndarray, labels: Sequence[int], kind: str = "linear",
             backbone: str = "", balanced: bool = True, seed: int = 0) -> Head:
    """Fit the new head. ``balanced`` reweights classes, which the medical and
    deepfake briefs need because their datasets are skewed."""
    from sklearn.linear_model import LogisticRegression
    from sklearn.neighbors import KNeighborsClassifier
    from sklearn.preprocessing import StandardScaler

    scaler = StandardScaler().fit(features)
    X = scaler.transform(features)
    if kind == "knn":
        model = KNeighborsClassifier(n_neighbors=5)
    else:
        model = LogisticRegression(max_iter=2000, random_state=seed,
                                   class_weight="balanced" if balanced else None)
    model.fit(X, labels)
    return Head(model=model, scaler=scaler, classes=sorted(set(labels)), backbone=backbone)


def fit_tuned_head(features: np.ndarray, labels: Sequence[int], positive: int, backbone: str = "",
                   alphas: Sequence[float] = (1.0, 100.0, 1000.0, 10000.0), folds: int = 5, seed: int = 0,
                   return_scores: bool = False):
    """Two-class linear head whose penalty and decision threshold come from the training data.

    Every candidate penalty is scored by out-of-fold ROC-AUC over ``folds`` stratified
    folds of the data passed in; the winner's out-of-fold scores then set the
    threshold with the best balanced accuracy. Pass training images only: the test
    set plays no part here. Returns ``(head, threshold, report)``; call an image
    positive when its probability for ``positive`` is at least ``threshold``.
    """
    from sklearn.linear_model import LogisticRegression
    from sklearn.model_selection import StratifiedKFold
    from sklearn.preprocessing import StandardScaler

    from .metrics import binary_report, roc_auc

    X, y = np.asarray(features), np.asarray(labels)

    def fit(rows, alpha):
        scaler = StandardScaler().fit(X[rows])
        model = LogisticRegression(C=1.0 / alpha, max_iter=2000, class_weight="balanced", random_state=seed)
        model.fit(scaler.transform(X[rows]), y[rows])
        return Head(model=model, scaler=scaler, classes=[int(c) for c in model.classes_], backbone=backbone)

    splits = list(StratifiedKFold(folds, shuffle=True, random_state=seed).split(X, y))
    scores = {}
    with warnings.catch_warnings():
        # scikit-learn 1.10 renames C to alpha; C also works on the older versions the pins allow
        warnings.filterwarnings("ignore", message=".*'C' was deprecated.*", category=FutureWarning)
        for alpha in alphas:
            oof = np.zeros(len(y))
            for tr, va in splits:
                h = fit(tr, alpha)
                oof[va] = h.predict_proba(X[va])[:, h.classes.index(positive)]
            scores[alpha] = oof
        aucs = {a: roc_auc(y, s, positive) for a, s in scores.items()}
        best = max(alphas, key=lambda a: aucs[a])
        head = fit(np.arange(len(y)), best)
    negative = next(c for c in head.classes if c != positive)

    def balanced(t):
        return binary_report(y, np.where(scores[best] >= t, positive, negative), positive=positive)["balanced_accuracy"]

    grid = [round(float(t), 3) for t in np.linspace(0.1, 0.9, 81)]
    threshold = max(grid, key=lambda t: (balanced(t), -abs(t - 0.5)))
    report = {
        "alpha": best, "threshold": threshold, "folds": folds, "n_train": int(len(y)),
        "cv_roc_auc_by_alpha": {str(a): round(float(v), 4) for a, v in aucs.items()},
        "cv_balanced_accuracy": balanced(threshold),
        "selected_on": "out-of-fold scores on the training images only"}
    if return_scores:
        report["oof_scores"] = scores[best]
    return head, threshold, report


def save_head(head: Head, path, class_names=None, input_size=None) -> str:
    """Save a linear head as a plain ``.npz`` (no pickle), so a trained model can be
    reloaded for inference on a new photo without retraining.

    Only the logistic-regression head is supported; the kNN baseline keeps its whole
    training set and is not meant to be shipped.
    """
    from sklearn.linear_model import LogisticRegression

    if not isinstance(head.model, LogisticRegression):
        raise TypeError("save_head supports the linear (logistic-regression) head only")
    names = list(class_names) if class_names is not None else [str(c) for c in head.classes]
    np.savez(path, coef=head.model.coef_, intercept=head.model.intercept_,
             classes=np.asarray(head.model.classes_), mean=head.scaler.mean_,
             scale=head.scaler.scale_, backbone=np.asarray(head.backbone),
             class_names=np.asarray(names),
             input_size=np.asarray(input_size if input_size is not None else (0, 0)))
    return str(path)


def load_head(path):
    """Inverse of :func:`save_head`. Returns ``(head, class_names, input_size)``;
    ``input_size`` is ``(w, h)`` of the training images, or None if not recorded."""
    from sklearn.linear_model import LogisticRegression
    from sklearn.preprocessing import StandardScaler

    z = np.load(path, allow_pickle=False)
    model = LogisticRegression()
    model.coef_, model.intercept_ = z["coef"], z["intercept"]
    model.classes_ = z["classes"]
    model.n_features_in_ = z["coef"].shape[1]
    scaler = StandardScaler()
    scaler.mean_, scaler.scale_ = z["mean"], z["scale"]
    scaler.var_ = z["scale"] ** 2
    scaler.n_features_in_ = z["mean"].shape[0]
    head = Head(model=model, scaler=scaler, classes=[int(c) for c in z["classes"]],
                backbone=str(z["backbone"]))
    size = tuple(int(v) for v in z["input_size"]) if "input_size" in z.files else (0, 0)
    return head, [str(n) for n in z["class_names"]], (size if size[0] else None)


def split(n: int, test_frac: float = 0.3, seed: int = 0):
    rng = np.random.default_rng(seed)
    idx = rng.permutation(n)
    cut = int(n * (1 - test_frac))
    return idx[:cut], idx[cut:]


def split3(n: int, test_frac: float = 0.3, val_frac: float = 0.0, seed: int = 0):
    """Train / validation / test, carved out of the same permutation as :func:`split`.

    The test block is taken from the end exactly as ``split`` takes it, with the
    same seed, so ``split3(..., val_frac=0)`` reproduces ``split`` and any
    validation block comes out of the training data only. That matters here: the
    committed test numbers must not move when a project starts using a
    validation set to investigate itself.
    """
    tr, te = split(n, test_frac, seed)
    if val_frac <= 0:
        return tr, np.array([], dtype=tr.dtype), te
    cut = int(round(len(tr) * (1 - val_frac)))
    return tr[:cut], tr[cut:], te


def baseline_vs_learned(images: Sequence[np.ndarray], labels: Sequence[int],
                        seed: int = 0, test_frac: float = 0.3,
                        val_frac: float = 0.0) -> dict:
    """Run both arms the briefs ask for and return the accuracy delta.

    Arm A: classical features + kNN (Week 11).
    Arm B: the configured backbone's features + a linear head (Week 12).

    ``val_frac`` splits a validation block off the *training* data, leaving the
    test block byte-identical to the ``val_frac=0`` case. Both heads are still
    fitted on the training block alone, so a validation set costs some training
    data but never touches test. Use it to look into why a model is weak without
    reading the test set, which may be looked at once.
    """
    from .metrics import classification_report

    tr, va, te = split3(len(images), test_frac, val_frac, seed)
    y = np.asarray(labels)

    feats_c = np.stack([classical_features(images[i]) for i in range(len(images))])
    head_c = fit_head(feats_c[tr], y[tr], kind="knn", backbone="classical kNN", seed=seed)
    rep_c = classification_report(y[te], head_c.predict(feats_c[te]))

    feats_l, used = extract_features(images)
    head_l = fit_head(feats_l[tr], y[tr], kind="linear", backbone=used, seed=seed)
    rep_l = classification_report(y[te], head_l.predict(feats_l[te]))

    return {
        "baseline": {"method": "classical features + kNN", **rep_c},
        "learned": {"method": f"{used} + linear head", **rep_l},
        "accuracy_delta": round(rep_l["accuracy"] - rep_c["accuracy"], 4),
        "n_train": int(len(tr)), "n_test": int(len(te)), "n_val": int(len(va)),
        "head": head_l, "features": feats_l, "test_idx": te, "val_idx": va,
        "train_idx": tr, "baseline_head": head_c, "baseline_features": feats_c,
    }


# --------------------------------------------------------------------------- #
# Interpretability
# --------------------------------------------------------------------------- #

def occlusion_map(img: np.ndarray, head: Head, target_class: int,
                  patch: int = 16, stride: int = 8) -> np.ndarray:
    """The course's Week-12 occlusion technique: slide a grey patch over the
    image and record how far the target class's probability falls.

    Model-agnostic, so it works for the classical head too -- which Grad-CAM
    does not. Returns a map the size of the grid, ready for ``viz.heatmap``.
    """
    h, w = img.shape[:2]
    ys = range(0, max(h - patch + 1, 1), stride)
    xs = range(0, max(w - patch + 1, 1), stride)
    variants, coords = [], []
    for y in ys:
        for x in xs:
            occ = img.copy()
            occ[y:y + patch, x:x + patch] = 128
            variants.append(occ)
            coords.append((y // stride, x // stride))
    feats, _ = extract_features(variants, head.backbone_key)
    probs = head.predict_proba(feats)
    col = head.classes.index(target_class) if target_class in head.classes else 0
    base_feats, _ = extract_features([img], head.backbone_key)
    base = float(head.predict_proba(base_feats)[0, col])
    grid = np.zeros((len(list(ys)), len(list(xs))), np.float32)
    for (r, c), p in zip(coords, probs[:, col]):
        if r < grid.shape[0] and c < grid.shape[1]:
            grid[r, c] = base - float(p)
    return grid
