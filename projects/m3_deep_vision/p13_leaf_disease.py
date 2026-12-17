"""Project 13 -- Egyptian Crop Leaf-Disease Classifier (Tier 3).

Classical baseline (colour/texture + kNN) first, then frozen-backbone + new head,
and the accuracy delta between them. Real PlantVillage data in ``data/plantvillage``
is used when present; otherwise a synthetic leaf set, labelled as such.

With the 32x32 38-class export (``data/plant32.npz``) this is a 38-way problem, much harder than the
healthy/diseased stand-in, and 32x32 pixels leave little lesion detail for any method.
"""
from __future__ import annotations

import pathlib

import cv2
import numpy as np

from cvkit import datasets, learn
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
            Param("class_names_file", "string", "Text file with one class name per line, in label order "
                  "(the 32x32 export stores only indices)"),
            Param("save_model", "string", "Write the trained head to this .npz path"),
            Param("model", "string", "Saved .npz head to classify `image` with, instead of training"),
            Param("image", "image", "Leaf photo to classify with `model`"),
            Param("seed", "integer", "Seed", default=0)],
)
def run(max_per_class: int = 100, class_names_file=None, save_model=None, model=None,
        image=None, seed: int = 0) -> Result:
    if model is not None:
        return _predict(model, image)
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
    names_source = "folder names" if source == "PlantVillage (real)" else "indices"
    if class_names_file:
        given = [ln.strip() for ln in pathlib.Path(class_names_file).read_text(encoding="utf-8").splitlines()
                 if ln.strip()]
        if len(given) != len(names):
            raise ValueError(f"class_names_file lists {len(given)} names but the data has {len(names)} classes")
        names, names_source = given, f"file {pathlib.Path(class_names_file).name}"
    res, out = classifier_result(images, labels, names, source, seed)
    res.metrics["class_names_source"] = names_source
    if save_model:
        res.metrics["saved_model"] = learn.save_head(
            out["head"], save_model, names, input_size=(images[0].shape[1], images[0].shape[0]))
    return res


def _predict(model, image) -> Result:
    """Classify one photo with a saved head (no retraining)."""
    if image is None:
        raise ValueError("`model` was given without an `image` to classify")
    img = cv2.imread(str(image)) if isinstance(image, (str, pathlib.Path)) else np.asarray(image)
    if img is None:
        raise FileNotFoundError(f"could not read image {image}")
    head, names, size = learn.load_head(model)
    if size:   # match the resolution the head was trained at
        img = cv2.resize(img, size, interpolation=cv2.INTER_AREA)
    feats, used = learn.extract_features([img], head.backbone_key)
    if used.split(" ")[0] not in head.backbone:
        raise RuntimeError(f"model was trained on '{head.backbone}' features but '{used}' is available")
    proba = head.predict_proba(feats)[0]
    order = np.argsort(proba)[::-1][:3]
    top = [{"class": names[int(head.model.classes_[i])] if int(head.model.classes_[i]) < len(names)
            else str(head.model.classes_[i]), "probability": round(float(proba[i]), 4)} for i in order]
    metrics = {"mode": "inference from saved model", "model_file": pathlib.Path(str(model)).name,
               "backbone": head.backbone, "prediction": top[0]["class"], "top3": top,
               "is_real_data": True,
               "note": "single-image prediction; no ground truth, so no accuracy is claimed"}
    return Result(metrics=metrics, images={"input": img}, frames=[img],
                  summary=f"Predicted {top[0]['class']} (p={top[0]['probability']:.2f}) with {head.backbone}.")
