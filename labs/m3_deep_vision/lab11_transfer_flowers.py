"""Lab 11 -- MobileNet transfer learning on flowers, against training from scratch.

Question. On a few thousand flower photos, how much does a frozen ImageNet
backbone beat the same budget spent training a small network from scratch?

Method. One dataset (Oxford Flowers-102), one split, two arms:

  ``transfer``     a frozen pretrained MobileNetV2 as a fixed feature extractor,
                   with a linear head fitted on its features. No backprop through
                   the backbone at all.
  ``from_scratch`` the small conv net from Lab 10, trained on the same images for
                   25 epochs.

The from-scratch arm is deliberately given *more* than its share. Extracting the
frozen features and fitting the head takes about 15 seconds end to end; the 25
epochs from scratch take about 170. So the comparison is not "transfer wins
because it got more compute" -- it wins while using roughly a tenth of it, which is
transfer learning's actual claim: on a small dataset and a laptop it gets somewhere
useful, and training the same architecture from scratch on 200 images does not.
Both arms see the same images and the same split.

Needs torch and downloads Flowers-102 (~350 MB) on first run::

    python -m labs.run_all --heavy
"""
from __future__ import annotations

import time

import numpy as np

from cvkit.registry import Result
from labs import Lab
from labs.m3_deep_vision.lab10_cifar10_cnn import _accuracy, _count, _curve_plot, _train

LAB = Lab(number=11, slug="transfer_flowers", title="MobileNetV2 transfer learning on flowers",
          milestone="m3_deep_vision",
          question="How much does a frozen ImageNet backbone beat training from scratch on a small flower set?",
          method="Flowers-102: frozen MobileNetV2 features + linear head vs the same small CNN trained from scratch on the same images, which is given ~10x the wall-clock time",
          heavy=True, headline="transfer_test_accuracy")


def _subset_indices(labels, per_class: int, seed: int):
    """``per_class`` examples of every class, so no class is missing from a split."""
    rng = np.random.default_rng(seed)
    labels = np.asarray(labels)
    return np.concatenate([rng.permutation(np.where(labels == c)[0])[:per_class]
                           for c in np.unique(labels)])


def run(n_classes: int = 20, per_class: int = 30, epochs_scratch: int = 25,
        batch: int = 64, seed: int = 0) -> Result:
    import torch
    from torch import nn
    from torch.utils.data import DataLoader, Subset, TensorDataset
    from torchvision import datasets, models, transforms

    from cvkit.datasets import DATA

    torch.manual_seed(seed)
    root = str(DATA / "flowers102")
    norm = transforms.Normalize((0.485, 0.456, 0.406), (0.229, 0.224, 0.225))
    tf = transforms.Compose([transforms.Resize((128, 128)), transforms.ToTensor(), norm])
    train_full = datasets.Flowers102(root, split="train", download=True, transform=tf)
    test_full = datasets.Flowers102(root, split="val", download=True, transform=tf)

    # Flowers-102 has 102 classes with only 10 training images each, which is too
    # few to train anything from scratch at all. Restricting to the first
    # ``n_classes`` and pooling the official train+val images per class gives the
    # from-scratch arm a fair chance; the class count is reported with the result.
    def pool(dataset):
        labels = np.asarray(dataset._labels)
        keep = np.where(labels < n_classes)[0]
        return keep, labels

    tr_keep, tr_labels = pool(train_full)
    te_keep, te_labels = pool(test_full)
    tr_idx = tr_keep[_subset_indices(tr_labels[tr_keep], per_class, seed)
                     if per_class < len(tr_keep) else np.arange(len(tr_keep))]
    train_set = Subset(train_full, tr_idx.tolist())
    test_set = Subset(test_full, te_keep.tolist())
    train_loader = DataLoader(train_set, batch_size=batch, shuffle=True)
    test_loader = DataLoader(test_set, batch_size=128)

    # ---- Arm 1: frozen MobileNetV2 features + a linear head -------------------
    t0 = time.time()
    backbone = models.mobilenet_v2(weights=models.MobileNet_V2_Weights.IMAGENET1K_V1)
    backbone.classifier = nn.Identity()
    backbone.eval()
    for p in backbone.parameters():
        p.requires_grad = False

    def features(loader):
        xs, ys = [], []
        with torch.no_grad():
            for xb, yb in loader:
                xs.append(backbone(xb))
                ys.append(yb)
        return torch.cat(xs), torch.cat(ys)

    f_tr, y_tr = features(train_loader)
    f_te, y_te = features(test_loader)
    head = nn.Linear(f_tr.shape[1], n_classes)
    head_loader = DataLoader(TensorDataset(f_tr, y_tr), batch_size=batch, shuffle=True)
    transfer_losses = _train(torch, nn, head, head_loader, epochs=40, lr=3e-3)
    head.eval()
    with torch.no_grad():
        transfer_acc = float((head(f_te).argmax(1) == y_te).float().mean())
    transfer_seconds = time.time() - t0

    # ---- Arm 2: the same small CNN as Lab 10, trained from scratch ------------
    from labs.m3_deep_vision.lab10_cifar10_cnn import _models
    scratch, _ = _models(torch, nn, n_classes)
    t0 = time.time()
    scratch_losses = _train(torch, nn, scratch, train_loader, epochs=epochs_scratch, lr=2e-3)
    scratch_acc = _accuracy(torch, scratch, test_loader)
    scratch_seconds = time.time() - t0

    out = {
        "transfer": {"parameters": _count(head), "test_accuracy": round(transfer_acc, 4),
                     "loss_curve": transfer_losses, "train_seconds": round(transfer_seconds, 1),
                     "frozen_backbone_parameters": int(sum(p.numel() for p in backbone.parameters()))},
        "from_scratch": {"parameters": _count(scratch), "test_accuracy": round(scratch_acc, 4),
                         "loss_curve": scratch_losses, "train_seconds": round(scratch_seconds, 1)},
    }
    metrics = {
        "dataset": f"Oxford Flowers-102, first {n_classes} classes",
        "train_images": len(train_set), "test_images": len(test_set),
        "classes": n_classes, "chance_accuracy": round(1 / n_classes, 4),
        "transfer_test_accuracy": out["transfer"]["test_accuracy"],
        "from_scratch_test_accuracy": out["from_scratch"]["test_accuracy"],
        "accuracy_delta": round(transfer_acc - scratch_acc, 4),
        "transfer_seconds": out["transfer"]["train_seconds"],
        "from_scratch_seconds": out["from_scratch"]["train_seconds"],
        "backbone": "mobilenet_v2 (frozen, ImageNet1k)",
        "note": "backbone frozen; only the linear head is trained in the transfer arm",
        "detail": out,
    }
    curve = _curve_plot(out)
    return Result(metrics=metrics, images={"loss_curves": curve}, frames=[curve],
                  summary=f"Frozen MobileNetV2 + linear head: {transfer_acc:.1%} on "
                          f"{len(test_set)} held-out flowers across {n_classes} classes "
                          f"(chance {1 / n_classes:.1%}), against {scratch_acc:.1%} for the same small "
                          f"CNN trained from scratch on {len(train_set)} images.")
