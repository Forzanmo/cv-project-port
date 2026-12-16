"""Dataset loading with an honest fallback.

Every learned project calls a loader here. If the real dataset is present under
``data/`` it is used; otherwise a synthetic stand-in from ``synth`` is used. The
loader reports which, and the project copies that into its metrics as
``data_source`` -- so a number on the scoreboard always says whether it came
from real data or from the synthetic stand-in.
"""
from __future__ import annotations

import glob
import os
from pathlib import Path

import cv2
import numpy as np

from . import synth

DATA = Path(os.environ.get("CVKIT_DATA", Path(__file__).resolve().parent.parent / "data"))
IMG_EXT = ("jpg", "jpeg", "png", "bmp")


def image_folder(name: str, max_per_class: int = 120, size=(96, 96), return_paths: bool = False):
    """``data/<name>/<class>/*.jpg`` -> (images, labels, class_names) or None."""
    root = DATA / name
    if not root.is_dir():
        return None
    classes = sorted(d.name for d in root.iterdir() if d.is_dir())
    if len(classes) < 2:
        # one level deeper, e.g. data/plantvillage/color/<class>
        subs = [d for d in root.iterdir() if d.is_dir()]
        if len(subs) == 1:
            root = subs[0]
            classes = sorted(d.name for d in root.iterdir() if d.is_dir())
    if len(classes) < 2:
        return None
    images, labels, kept = [], [], []
    for ci, cname in enumerate(classes):
        paths = sorted(p for e in IMG_EXT for p in glob.glob(str(root / cname / f"*.{e}")))
        for p in paths[:max_per_class]:
            im = cv2.imread(p)
            if im is not None:
                images.append(cv2.resize(im, size, interpolation=cv2.INTER_AREA))
                labels.append(ci)
                kept.append(p)
    if len(set(labels)) < 2:
        return None
    names = [c.split("_", 1)[-1] if c[:1].isdigit() else c for c in classes]
    return (images, labels, names, kept) if return_paths else (images, labels, names)


def plant32(per_class: int = 40, seed: int = 0):
    """Downsampled PlantVillage (32x32, 38 classes) from ``data/plant32.npz``. None if absent.

    Class names are not stored in the file, so classes are reported as indices.
    Assumes RGB channel order (the usual for numpy exports) and converts to BGR.
    """
    path = DATA / "plant32.npz"
    if not path.exists():
        return None
    z = np.load(path, allow_pickle=False)           # never unpickle an untrusted file
    x, y = z["train_images"], z["train_labels"].astype(int)
    rng = np.random.default_rng(seed)
    keep = np.concatenate([rng.permutation(np.where(y == c)[0])[:per_class] for c in np.unique(y)])
    images = [cv2.cvtColor(np.clip(i, 0, 255).astype(np.uint8), cv2.COLOR_RGB2BGR) for i in x[keep]]
    return images, [int(v) for v in y[keep]], [f"class_{int(c)}" for c in np.unique(y)]


def medmnist_graded(flag: str = "retinamnist", max_n: int = 800,
                    splits: tuple = ("train", "val", "test")):
    """MedMNIST with the original multi-level label kept: ``(images, grades, grade_names)``.

    RetinaMNIST carries five diabetic-retinopathy grades (0 = none ... 4 = proliferative).
    Needs the file ``data/<flag>.npz`` (or network access to Zenodo). None if unavailable.

    All of MedMNIST's own splits are pooled by default. The severity stretch goal
    stratifies the *test* predictions by grade, and RetinaMNIST's rarer grades hold
    only a few dozen images in any one split -- stratifying a 400-image split left
    two images in some cells, which is a number no one should read. The train/test
    split that matters is the one ``learn.baseline_vs_learned`` makes over this
    pool, so pooling here does not leak: nothing is fitted before it.
    """
    try:
        import medmnist
        from medmnist import INFO
        cls = getattr(medmnist, INFO[flag]["python_class"])
        DATA.mkdir(parents=True, exist_ok=True)
        xs, ys = [], []
        for split in splits:
            try:
                ds = cls(split=split, download=True, root=str(DATA), size=28)
            except Exception:
                continue
            xs.append(ds.imgs)
            ys.append(ds.labels.ravel())
        if not xs:
            return None
        x = np.concatenate(xs)[:max_n]
        y = np.concatenate(ys)[:max_n]
        images = [cv2.resize(cv2.cvtColor(i, cv2.COLOR_GRAY2BGR) if i.ndim == 2 else i, (64, 64)) for i in x]
        return images, [int(v) for v in y], [str(v) for v in INFO[flag]["label"].values()]
    except Exception:
        return None


def medmnist_set(flag: str = "pneumoniamnist", max_n: int = 600):
    """MedMNIST via its own package (auto-downloads ~4 MB). None if unavailable."""
    try:
        import medmnist
        from medmnist import INFO
        cls = getattr(medmnist, INFO[flag]["python_class"])
        ds = cls(split="test", download=True, root=str(DATA), size=28)
        x, y = ds.imgs[:max_n], ds.labels[:max_n].ravel()
        images = [cv2.cvtColor(cv2.resize(i, (64, 64)), cv2.COLOR_GRAY2BGR) if i.ndim == 2
                  else cv2.resize(i, (64, 64)) for i in x]
        return images, [int(v) for v in y], [str(v) for v in INFO[flag]["label"].values()]
    except Exception:
        return None


def ahcd(max_per_class: int = 80, seed: int = 0):
    """AHCD CSVs from Kaggle (32x32 flattened, 28 letters). None if absent.

    The CSV is ordered by class, so taking the first N rows would silently yield
    only the first few letters. Sample ``max_per_class`` rows from every class.
    """
    root = DATA / "ahcd"
    imgs_csv = sorted(glob.glob(str(root / "**" / "*rainImages*.csv"), recursive=True))
    labs_csv = sorted(glob.glob(str(root / "**" / "*rainLabel*.csv"), recursive=True))
    if not imgs_csv or not labs_csv:
        return None
    x = np.loadtxt(imgs_csv[0], delimiter=",", dtype=np.uint8)
    y = np.loadtxt(labs_csv[0], delimiter=",", dtype=int) - 1          # labels are 1..28
    rng = np.random.default_rng(seed)
    keep = np.concatenate([rng.permutation(np.where(y == c)[0])[:max_per_class] for c in np.unique(y)])
    # AHCD is stored transposed; a transpose puts the letters upright
    images = [255 - r.reshape(32, 32).T for r in x[keep]]      # dark ink on light, like a printed page
    return images, [int(v) for v in y[keep]], [str(c) for c in np.unique(y)]


def shanghaitech_b(split: str = "train", n: int = 40, size=(512, 384), seed: int = 0):
    """ShanghaiTech Part B -> list of (BGR image resized to ``size`` (w,h), head points scaled to it).

    Returns None if the dataset is absent.
    """
    root = DATA / "shanghaitech" / "ShanghaiTech" / "part_B" / f"{split}_data"
    imgs = sorted(glob.glob(str(root / "images" / "*.jpg")))
    if not imgs:
        return None
    import scipy.io as sio
    rng = np.random.default_rng(seed)
    out = []
    for path in rng.permutation(imgs)[:n]:
        name = os.path.basename(path)[:-4]
        mat = root / "ground-truth" / f"GT_{name}.mat"
        if not mat.exists():
            continue
        im = cv2.imread(path)
        if im is None:
            continue
        pts = sio.loadmat(str(mat))["image_info"][0, 0][0, 0][0]
        h, w = im.shape[:2]
        sx, sy = size[0] / w, size[1] / h
        scaled = [(int(x * sx), int(y * sy)) for x, y in pts if 0 <= x < w and 0 <= y < h]
        out.append((cv2.resize(im, size), scaled))
    return out or None


def crowd_clip_frames(n: int = 10, size=(512, 384), seed: int = 0, name: str = "crowd"):
    """``n`` evenly spaced frames of a real crowd video, or None if there is none.

    ShanghaiTech ships stills, so the rate-of-increase stretch goal has no real
    video to run on unless you supply one: drop a clip at ``data/crowd.mp4``
    (or .avi/.mov) and project 17 measures the rate across consecutive frames
    instead of across scenes sorted by head count.
    """
    paths = [DATA / f"{name}.{e}" for e in ("mp4", "avi", "mov", "mkv")]
    path = next((p for p in paths if p.exists()), None)
    if path is None:
        return None
    cap = cv2.VideoCapture(str(path))
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    if total <= 0:
        cap.release()
        return None
    wanted = np.linspace(0, max(total - 1, 0), n).astype(int)
    frames = []
    for idx in wanted:
        cap.set(cv2.CAP_PROP_POS_FRAMES, int(idx))
        ok, frame = cap.read()
        if ok:
            frames.append(cv2.resize(frame, size))
    cap.release()
    return frames or None


def synthetic_binary(kind: str, n_per_class: int = 90, seed: int = 0):
    """Labelled synthetic sets for CI and offline demos."""
    images, labels = [], []
    for c in (0, 1):
        for i in range(n_per_class):
            s = seed * 10000 + i
            if kind == "leaf":
                images.append(synth.leaf_photo(healthy=(c == 0), seed=s))
            elif kind == "face":
                images.append(synth.face_patch(fake=(c == 1), seed=s))
            elif kind == "xray":
                images.append(synth.xray_patch(abnormal=(c == 1), seed=s))
            labels.append(c)
    names = {"leaf": ["healthy", "diseased"], "face": ["real", "fake"], "xray": ["normal", "pneumonia"]}[kind]
    return images, labels, names


def synthetic_glyphs(n_classes: int = 10, n_per_class: int = 40, seed: int = 0):
    images, labels = [], []
    for c in range(n_classes):
        for i in range(n_per_class):
            images.append(synth.glyph_image(c, seed * 10000 + i))
            labels.append(c)
    return images, labels, [str(c) for c in range(n_classes)]
