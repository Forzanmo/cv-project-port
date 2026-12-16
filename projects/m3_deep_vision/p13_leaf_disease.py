"""Project 13 -- Egyptian Crop Leaf-Disease Classifier (Tier 3).

Classical baseline (colour/texture + kNN) first, then frozen-backbone + new head,
and the accuracy delta between them. Real PlantVillage data in ``data/plantvillage``
is used when present; otherwise a synthetic leaf set, labelled as such.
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
    params=[Param("max_per_class", "integer", "Images per class to use", default=120),
            Param("seed", "integer", "Seed", default=0)],
)
def run(max_per_class: int = 120, seed: int = 0) -> Result:
    real = datasets.image_folder("plantvillage", max_per_class, size=(96, 96))
    if real:
        images, labels, names = real
        source = "PlantVillage (real)"
    else:
        images, labels, names = datasets.synthetic_binary("leaf", max_per_class // 2 or 60, seed)
        source = "synthetic stand-in (real dataset not found)"
    res, _ = classifier_result(images, labels, names, source, seed)
    return res
