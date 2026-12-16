"""Project 9 -- Pilgrim ID & Luggage-Tag Rectifier (Tier 2).

Homography rectification (as Project 1) + an ISP-style correction stage (white
balance + CLAHE) before any OCR. Stretch done: character accuracy of OCR on the
rectified output, with vs without the correction -- the measured claim of the
project.

This is also the project that *is* the shared harsh-conditions layer: the
``enhance`` stage in cvkit.harsh is what every other project can switch on.
"""
from __future__ import annotations

import difflib

import cv2
import numpy as np

from cvkit import classical, geometry, harsh, synth, viz
from cvkit.registry import Param, Result, register

_OCR = None
_OCR_ENGINE = None


def ocr_text(img) -> str:
    """Tesseract if installed, else EasyOCR, else '' (reported honestly).

    ``_OCR_ENGINE`` records which one answered, so the character-accuracy number
    in the metrics always carries the name of the reader that produced it.
    """
    global _OCR, _OCR_ENGINE
    try:
        import pytesseract
        text = pytesseract.image_to_string(img, config="--psm 6").strip()
        _OCR_ENGINE = "pytesseract"
        return text
    except Exception:
        pass
    try:
        if _OCR is None:
            import easyocr
            _OCR = easyocr.Reader(["en"], gpu=False, verbose=False)
        _OCR_ENGINE = "easyocr (CRAFT + CRNN, CPU)"
        return " ".join(_OCR.readtext(img, detail=0))
    except Exception:
        return ""


def char_accuracy(pred: str, truth: str) -> float:
    norm = lambda s: "".join(s.upper().split())
    a, b = norm(pred), norm(truth)
    return difflib.SequenceMatcher(None, a, b).ratio() if b else 0.0


def rectify_id(img):
    edges = cv2.dilate(classical.auto_canny(img), np.ones((3, 3), np.uint8))
    quad = classical.largest_quad(edges)
    if quad is None:
        quad = classical.quad_from_hough(edges)
    if quad is None:
        return None, None
    flat, _ = geometry.rectify(img, quad)
    return flat, quad


@register(
    id=9, slug="id_rectifier", title="Pilgrim ID & Luggage-Tag Rectifier", tier=2,
    milestone="m2_camera_pipeline",
    problem="Rectify and clean ID/tag photos taken in harsh outdoor light so text is readable.",
    pipeline="homography rectify -> white balance -> CLAHE (+shadow flatten) -> optional OCR",
    stretch="OCR character accuracy with vs without correction",
    harsh_aware=True,
    params=[Param("image", "image", "ID/tag photo (omit for synthetic)"),
            Param("condition", "string", "clean|harsh_sun|night|shadow", default="shadow"),
            Param("enhance", "boolean", "Apply the correction stage", default=True),
            Param("expected_text", "string", "The text actually printed on the card, to score OCR against (required with run_ocr on a real photo)"),
            Param("run_ocr", "boolean", "Run OCR on the result (needs tesseract or easyocr)", default=False),
            Param("seed", "integer", "Seed", default=0)],
)
def run(image=None, condition="shadow", enhance=True, expected_text=None, run_ocr=False, seed=0) -> Result:
    truth_text = expected_text or synth.ID_CARD_TEXT
    if image:
        img = cv2.imread(image)
    else:
        img, _, truth_text = synth.id_card_photo(seed)
    pristine = img.copy()
    img = harsh.degrade(img, condition, seed)
    flat, quad = rectify_id(img)
    if flat is None:
        return Result(metrics={"rectified": False}, images={"result": img}, summary="Card not found.")
    fixed = harsh.enhance(flat, "full") if enhance else flat

    def legibility(x):
        g = cv2.cvtColor(x, cv2.COLOR_BGR2GRAY)
        return float(cv2.Laplacian(g, cv2.CV_64F).var())

    def contrast(x):
        g = cv2.cvtColor(x, cv2.COLOR_BGR2GRAY)
        return float(g.std())

    # Legibility = how much of the clean card's text survives binarisation. Plain
    # contrast (std) is a poor proxy: flattening a shadow *lowers* std while making
    # the text far easier to read, so we measure the thing we care about.
    ref_flat, _ = rectify_id(pristine)

    def ink(x, size):
        g = cv2.cvtColor(cv2.resize(x, size), cv2.COLOR_BGR2GRAY)
        g = cv2.GaussianBlur(g, (3, 3), 0)
        return cv2.adaptiveThreshold(g, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY_INV, 31, 12) > 0

    from cvkit.metrics import iou as _iou
    size = (480, 300)
    iou_before = _iou(ink(flat, size), ink(ref_flat, size)) if ref_flat is not None else float("nan")
    iou_after = _iou(ink(fixed, size), ink(ref_flat, size)) if ref_flat is not None else float("nan")

    metrics = {"rectified": True, "ink_iou_before": round(iou_before, 4), "ink_iou_after": round(iou_after, 4), "output_size": f"{flat.shape[1]}x{flat.shape[0]}",
               "contrast_before": round(contrast(flat), 1), "contrast_after": round(contrast(fixed), 1),
               "sharpness_before": round(legibility(flat), 1), "sharpness_after": round(legibility(fixed), 1),
               "condition": condition, "enhanced": enhance}
    if run_ocr:
        before = ocr_text(flat)
        after = ocr_text(fixed)
        metrics["ocr_char_accuracy_before"] = round(char_accuracy(before, truth_text), 3)
        metrics["ocr_char_accuracy_after"] = round(char_accuracy(after, truth_text), 3)
        metrics["ocr_available"] = bool(before or after)
        metrics["ocr_engine"] = _OCR_ENGINE or "none installed"
        metrics["ocr_text_after"] = after
        metrics["ocr_scored_against"] = truth_text
    return Result(metrics=metrics,
                  images={"input": img, "rectified": flat, "corrected": fixed,
                          "panel": viz.grid([viz.label(img, "input"), viz.label(flat, "rectified"),
                                             viz.label(fixed, "corrected")], cols=3)},
                  frames=[img, viz.draw_quad(img, quad), flat, fixed],
                  summary=f"Text legibility (ink IoU vs clean) {metrics['ink_iou_before']} -> {metrics['ink_iou_after']}.")
