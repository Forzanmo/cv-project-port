"""Project 13 -- Egyptian Crop Leaf-Disease Classifier (Tier 3).

Classical baseline (colour/texture + kNN) first, then frozen-backbone + new head,
and the accuracy delta between them. Real PlantVillage data in ``data/plantvillage``
is used when present; otherwise a synthetic leaf set, labelled as such.

With the 32x32 38-class export (``data/plant32.npz``) this is a 38-way problem, much harder than the
healthy/diseased stand-in, and 32x32 pixels leave little lesion detail for any method.
"""
from __future__ import annotations

from cvkit import datasets
from cvkit.registry import Param, Result, register

from ._common import classifier_result


@register(
    id=13, slug="leaf_disease", title="Egyptian Crop Leaf-Disease Classifier", tier=3,
    milestone="m3_deep_vision",
    problem="Classify leaf disease from phone photos with a transfer-learning story.",
    pipeline="colour/texture + kNN baseline -> frozen backbone + new head -> compare",
    stretch="Free Hugging Face Spaces demo",
    needs_dataset="PlantVillage (data/plantvillage/<class>/*.jpg)",
    params=[Param("max_per_class", "integer", "Images per class to use", default=100),
            Param("seed", "integer", "Seed", default=0)],
)
def run(max_per_class: int = 100, seed: int = 0) -> Result:
    real = datasets.plant32(max_per_class, seed)
    source = "PlantVillage 32x32, 38 classes (real)"
    if not real:
        real = datasets.image_folder("plantvillage", max_per_class, size=(96, 96))
        source = "PlantVillage (real)"
    if real:
        images, labels, names = real
    else:
        images, labels, names = datasets.synthetic_binary("leaf", max_per_class // 2 or 60, seed)
        source = "synthetic stand-in (real dataset not found)"
    res, _ = classifier_result(images, labels, names, source, seed)
    return res
