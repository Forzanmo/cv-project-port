"""Reproducible, 20-class Flowers-102 inference demo; no pickle loading."""
from functools import lru_cache
from pathlib import Path
import json
import numpy as np

CLASSES = (
    "pink primrose", "hard-leaved pocket orchid", "canterbury bells",
    "sweet pea", "english marigold", "tiger lily", "moon orchid",
    "bird of paradise", "monkshood", "globe thistle", "snapdragon",
    "colt's foot", "king protea", "spear thistle", "yellow iris",
    "globe-flower", "purple coneflower", "peruvian lily", "balloon flower",
    "giant white arum lily",
)
# Label order: Oxford Flowers-102, also documented by TFDS:
# https://github.com/tensorflow/datasets/blob/master/tensorflow_datasets/datasets/oxford_flowers102/oxford_flowers102_dataset_builder.py

@lru_cache(maxsize=1)
def backbone():
    from torch import nn
    from torchvision import models
    model = models.mobilenet_v2(weights=models.MobileNet_V2_Weights.IMAGENET1K_V1)
    model.classifier = nn.Identity()
    model.eval()
    for p in model.parameters():
        p.requires_grad_(False)
    return model

def transform():
    from torchvision import transforms
    return transforms.Compose([
        transforms.Resize((128, 128)), transforms.ToTensor(),
        transforms.Normalize((0.485, 0.456, 0.406), (0.229, 0.224, 0.225)),
    ])

def features(loader):
    import torch
    out, labels = [], []
    with torch.inference_mode():
        for images, y in loader:
            out.append(backbone()(images).cpu().numpy())
            labels.append(y.cpu().numpy())
    return np.concatenate(out), np.concatenate(labels)

def train(root: Path, out: Path):
    """Fit on official train split; evaluate on official validation split."""
    import torch
    from sklearn.linear_model import LogisticRegression
    from torch.utils.data import DataLoader, Subset
    from torchvision import datasets
    torch.manual_seed(0)
    root.mkdir(parents=True, exist_ok=True)

    def loader(split):
        ds = datasets.Flowers102(str(root), split=split, download=True,
                                 transform=transform())
        ids = [i for i, c in enumerate(ds._labels) if c < len(CLASSES)]
        return DataLoader(Subset(ds, ids), batch_size=32, shuffle=False)

    x, y = features(loader("train"))
    xv, yv = features(loader("val"))
    model = LogisticRegression(max_iter=2000, random_state=0).fit(x, y)
    if not np.array_equal(model.classes_, np.arange(len(CLASSES))):
        raise RuntimeError("Expected all 20 label IDs in training split")
    score = float(model.score(xv, yv))
    out.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out / "flower_head.npz", coef=model.coef_,
                        intercept=model.intercept_, classes=model.classes_)
    manifest = {
        "dataset": "Oxford Flowers-102, first 20 classes",
        "train_split": "official train", "evaluation_split": "official val",
        "n_train": len(y), "n_validation": len(yv), "validation_accuracy": score,
        "backbone": "MobileNetV2 ImageNet1K V1, frozen",
        "head": "multiclass logistic regression",
        "labels": list(CLASSES), "seed": 0,
        "torch_version": torch.__version__,
    }
    (out / "flower_manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    print(json.dumps(manifest, indent=2))

def predict(image, artifact_dir: Path):
    from PIL import Image
    import torch
    with np.load(artifact_dir / "flower_head.npz", allow_pickle=False) as f:
        coef, intercept, ids = f["coef"], f["intercept"], f["classes"]
    if (coef.shape != (20, 1280) or intercept.shape != (20,) or
            not np.array_equal(ids, np.arange(20)) or
            not np.isfinite(coef).all() or not np.isfinite(intercept).all()):
        raise ValueError("Invalid flower model artifact")
    with torch.inference_mode():
        tensor = transform()(Image.fromarray(image).convert("RGB")).unsqueeze(0)
        feat = backbone()(tensor).cpu().numpy()[0]
    logits = coef @ feat + intercept
    p = np.exp(logits - logits.max())
    p /= p.sum()
    return {CLASSES[i]: float(p[i]) for i in np.argsort(p)[::-1][:5]}

if __name__ == "__main__":
    import argparse
    p = argparse.ArgumentParser()
    p.add_argument("--data", default="data/flowers102")
    p.add_argument("--out", default="outputs/flower-demo")
    args = p.parse_args()
    train(Path(args.data), Path(args.out))
