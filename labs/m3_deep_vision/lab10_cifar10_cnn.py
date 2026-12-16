"""Lab 10 -- a CNN from scratch on CIFAR-10, against an MLP baseline.

Question. How much of CIFAR-10 accuracy comes from convolution itself, rather
than from having more parameters to throw at the problem?

Method. Train two networks on the same images, for the same number of epochs,
with the same optimiser: a small conv net, and a fully-connected MLP sized to have
*more* parameters than the conv net. Report test accuracy for both.

Matching the parameter budget is the point. The usual version of this comparison
gives the CNN more capacity as well as a better inductive bias and then credits the
whole gap to convolution. Here the MLP is the larger model, so whatever gap
remains is attributable to weight sharing and locality rather than to size.

The training set gets random crops and horizontal flips. Without them the conv net
is the model that suffers: at six epochs and no augmentation it reached only 45.7%
against the MLP's 42.9%, which understates convolution's advantage rather than
measuring it -- an undertrained CNN and an overfitting MLP meet in the middle.
Both arms get the same augmented data, so the comparison stays fair.

This lab needs torch and downloads CIFAR-10 (~170 MB) on first run, and takes
roughly 20 minutes on a laptop CPU::

    python -m labs.run_all --heavy
"""
from __future__ import annotations

import time

import numpy as np

from cvkit import viz
from cvkit.registry import Result
from labs import Lab

LAB = Lab(number=10, slug="cifar10_cnn", title="CNN from scratch on CIFAR-10 vs an MLP baseline",
          milestone="m3_deep_vision",
          question="How much CIFAR-10 accuracy comes from convolution rather than from parameter count?",
          method="a small conv net and a deliberately larger MLP trained on the same data for the same epochs",
          heavy=True, headline="cnn_test_accuracy")


def _models(torch, nn, n_classes: int = 10):
    """``(cnn, mlp)``. The MLP is sized to hold *more* parameters than the CNN."""
    cnn = nn.Sequential(
        nn.Conv2d(3, 32, 3, padding=1), nn.BatchNorm2d(32), nn.ReLU(),
        nn.Conv2d(32, 32, 3, padding=1), nn.BatchNorm2d(32), nn.ReLU(),
        nn.MaxPool2d(2),                                        # 16x16
        nn.Conv2d(32, 64, 3, padding=1), nn.BatchNorm2d(64), nn.ReLU(),
        nn.Conv2d(64, 64, 3, padding=1), nn.BatchNorm2d(64), nn.ReLU(),
        nn.MaxPool2d(2),                                        # 8x8
        nn.Conv2d(64, 128, 3, padding=1), nn.BatchNorm2d(128), nn.ReLU(),
        nn.AdaptiveAvgPool2d(1), nn.Flatten(),
        nn.Dropout(0.2), nn.Linear(128, n_classes),
    )
    mlp = nn.Sequential(
        nn.Flatten(), nn.Linear(3 * 32 * 32, 320), nn.ReLU(),
        nn.Linear(320, 320), nn.ReLU(),
        nn.Dropout(0.2), nn.Linear(320, n_classes),
    )
    return cnn, mlp


def _count(model) -> int:
    return int(sum(p.numel() for p in model.parameters() if p.requires_grad))


def _train(torch, nn, model, loader, epochs: int, lr: float = 2e-3) -> list[float]:
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    loss_fn = nn.CrossEntropyLoss()
    losses = []
    model.train()
    for _ in range(epochs):
        total, seen = 0.0, 0
        for xb, yb in loader:
            opt.zero_grad()
            loss = loss_fn(model(xb), yb)
            loss.backward()
            opt.step()
            total += float(loss.detach()) * len(yb)
            seen += len(yb)
        losses.append(round(total / max(seen, 1), 4))
    return losses


def _accuracy(torch, model, loader) -> float:
    model.eval()
    right, seen = 0, 0
    with torch.no_grad():
        for xb, yb in loader:
            right += int((model(xb).argmax(1) == yb).sum())
            seen += len(yb)
    return right / max(seen, 1)


def run(epochs: int = 20, n_train: int = 20000, n_test: int = 2000, batch: int = 128,
        seed: int = 0) -> Result:
    import torch
    from torch import nn
    from torch.utils.data import DataLoader, Subset
    from torchvision import datasets, transforms

    from cvkit.datasets import DATA

    torch.manual_seed(seed)
    mean, std = (0.4914, 0.4822, 0.4465), (0.2470, 0.2435, 0.2616)
    norm = transforms.Compose([transforms.ToTensor(), transforms.Normalize(mean, std)])
    train_tf = transforms.Compose([
        transforms.RandomCrop(32, padding=4), transforms.RandomHorizontalFlip(), norm])
    root = str(DATA / "cifar10")
    train_full = datasets.CIFAR10(root, train=True, download=True, transform=train_tf)
    test_full = datasets.CIFAR10(root, train=False, download=True, transform=norm)

    # A fixed subset, so the run is minutes on a CPU and reproducible. The size is
    # reported with every number below: 10k images is a quarter of CIFAR-10, and a
    # test accuracy from it must not be quoted as a full-dataset result.
    rng = np.random.default_rng(seed)
    tr_idx = rng.permutation(len(train_full))[:n_train]
    te_idx = rng.permutation(len(test_full))[:n_test]
    train_loader = DataLoader(Subset(train_full, tr_idx.tolist()), batch_size=batch, shuffle=True)
    test_loader = DataLoader(Subset(test_full, te_idx.tolist()), batch_size=256)

    cnn, mlp = _models(torch, nn)
    out = {}
    for name, model in (("cnn", cnn), ("mlp", mlp)):
        t0 = time.time()
        losses = _train(torch, nn, model, train_loader, epochs)
        acc = _accuracy(torch, model, test_loader)
        out[name] = {"parameters": _count(model), "test_accuracy": round(acc, 4),
                     "final_train_loss": losses[-1], "loss_curve": losses,
                     "train_seconds": round(time.time() - t0, 1)}

    metrics = {
        "dataset": "CIFAR-10", "train_images": int(n_train), "test_images": int(n_test),
        "epochs": epochs, "augmentation": "random 32x32 crop from 4-px padding + horizontal flip",
        "note": "trained on a fixed subset of CIFAR-10, not the full 50k",
        "cnn_parameters": out["cnn"]["parameters"], "mlp_parameters": out["mlp"]["parameters"],
        "mlp_is_larger": bool(out["mlp"]["parameters"] > out["cnn"]["parameters"]),
        "cnn_test_accuracy": out["cnn"]["test_accuracy"],
        "mlp_test_accuracy": out["mlp"]["test_accuracy"],
        "accuracy_delta": round(out["cnn"]["test_accuracy"] - out["mlp"]["test_accuracy"], 4),
        "detail": out,
    }
    curve = _curve_plot(out)
    return Result(metrics=metrics, images={"loss_curves": curve}, frames=[curve],
                  summary=f"CNN {out['cnn']['test_accuracy']:.1%} vs MLP "
                          f"{out['mlp']['test_accuracy']:.1%} test accuracy on {n_test} CIFAR-10 images "
                          f"after {epochs} epochs on {n_train} training images -- with the MLP holding "
                          f"{out['mlp']['parameters']:,} parameters to the CNN's "
                          f"{out['cnn']['parameters']:,}.")


def _curve_plot(out, size=(360, 640)):
    """Training loss per epoch for both models, drawn without matplotlib."""
    import cv2

    h, w = size
    img = np.full((h, w, 3), 24, np.uint8)
    all_losses = [v for m in out.values() for v in m["loss_curve"]]
    lo, hi = min(all_losses), max(all_losses)
    span = max(hi - lo, 1e-6)
    for (name, model), colour in zip(out.items(), (viz.GREEN, viz.YELLOW)):
        pts = []
        n = len(model["loss_curve"])
        for i, v in enumerate(model["loss_curve"]):
            x = int(50 + i * (w - 80) / max(n - 1, 1))
            y = int(h - 40 - (v - lo) / span * (h - 80))
            pts.append((x, y))
        cv2.polylines(img, [np.array(pts, np.int32)], False, colour, 2, cv2.LINE_AA)
        cv2.putText(img, f"{name} (acc {model['test_accuracy']:.1%})",
                    (54, 26 + 22 * list(out).index(name)), cv2.FONT_HERSHEY_SIMPLEX, 0.5,
                    colour, 1, cv2.LINE_AA)
    cv2.putText(img, "training loss per epoch", (54, h - 14), cv2.FONT_HERSHEY_SIMPLEX, 0.5,
                viz.WHITE, 1, cv2.LINE_AA)
    return img
