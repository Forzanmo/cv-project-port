"""Project 14 -- Arabic OCR Character/Word Classifier (Tier 3).

Binarise -> connected-component character segmentation -> frozen-feature
classifier on each character. Stretch done: chain it into a word reader and
report word-level accuracy, not just character-level.

With real AHCD in ``data/ahcd`` the classifier trains on genuine handwritten
Arabic letters. Without it a synthetic glyph alphabet stands in, and the metrics
say so. Words are rendered by placing glyphs on a line, so segmentation and the
word-level reader are exercised either way.
"""
from __future__ import annotations

import cv2
import numpy as np

from cvkit import classical, datasets, learn, viz
from cvkit.registry import Param, Result, register


def segment_characters(line_img, min_area=40):
    """Binarise, find connected components, return glyph crops left-to-right.

    Arabic reads right-to-left, so ``rtl=True`` reverses the order.
    """
    g = line_img if line_img.ndim == 2 else cv2.cvtColor(line_img, cv2.COLOR_BGR2GRAY)
    bw = classical.otsu(g, invert=True)
    # Arabic letters carry dots above/below the body: bridge them vertically so a
    # dot is not counted as its own character, without bridging the gaps between letters.
    bw = cv2.dilate(bw, np.ones((13, 3), np.uint8))
    n, _, stats, _ = cv2.connectedComponentsWithStats(bw)
    boxes = [tuple(stats[i][:4]) for i in range(1, n) if stats[i][4] >= min_area]
    boxes.sort(key=lambda b: b[0])
    return [g[y:y + h, x:x + w] for x, y, w, h in boxes], boxes


def to_glyph(crop, size=48):
    h, w = crop.shape[:2]
    s = max(h, w)
    canvas = np.full((s, s), 245, np.uint8)
    canvas[(s - h) // 2:(s - h) // 2 + h, (s - w) // 2:(s - w) // 2 + w] = crop
    return cv2.resize(canvas, (size, size), interpolation=cv2.INTER_AREA)


def render_word(labels, seed, rng, bank=None, gap=14):
    """Lay glyphs on one line. With a bank of real glyphs (AHCD), draw them from it."""
    if bank is not None:
        glyphs = [cv2.resize(bank[l][int(rng.integers(len(bank[l])))], (48, 48)) for l in labels]
    else:
        glyphs = [datasets.synth.glyph_image(l, seed * 977 + i) for i, l in enumerate(labels)]
    h = glyphs[0].shape[0]
    line = np.full((h + 24, sum(g.shape[1] for g in glyphs) + gap * (len(glyphs) + 1)), 245, np.uint8)
    x = gap
    for g in glyphs:
        line[12:12 + h, x:x + g.shape[1]] = g
        x += g.shape[1] + gap
    return line


@register(
    id=14, slug="arabic_ocr", title="Arabic OCR Character/Word Classifier", tier=3,
    milestone="m3_deep_vision",
    problem="Classify characters and read whole words from document images.",
    pipeline="binarise -> connected components -> frozen features + head -> word reader",
    stretch="Word-level accuracy",
    needs_dataset="AHCD (data/ahcd/*.csv) from Kaggle mloey1/ahcd1",
    params=[Param("n_words", "integer", "Words to read for the word-level score", default=200),
            Param("word_len", "integer", "Characters per word", default=4),
            Param("seed", "integer", "Seed", default=0)],
)
def run(n_words=200, word_len=4, seed=0) -> Result:
    real = datasets.ahcd(80, seed)
    if real:
        images, labels, names = real
        images = [cv2.resize(i, (48, 48)) for i in images]
        raw = list(images)          # the letters as words show them, before normalisation
        source = "AHCD (real)"
    else:
        images, labels, names = datasets.synthetic_glyphs(10, 40, seed)
        source = "synthetic glyph alphabet (real AHCD not found)"
    # Train on the same tight-crop + pad normalisation the segmenter will produce,
    # otherwise the classifier sees a different distribution at test time.
    def normalise(img):
        ink = classical.otsu(img, invert=True)
        ys, xs = np.where(ink > 0)
        crop = img[ys.min():ys.max() + 1, xs.min():xs.max() + 1] if ys.size else img
        return to_glyph(crop)

    images = [normalise(i) for i in images]
    tr, te = learn.split(len(images), 0.25, seed)
    # Words are built only from test-split letters. A bank drawn from every image
    # let a word reuse letters the classifier was trained on, inflating the score.
    bank = None
    if real:
        bank = {}
        for i in te:
            bank.setdefault(labels[i], []).append(raw[i])
    feats, used = learn.extract_features(images)
    y = np.asarray(labels)
    head = learn.fit_head(feats[tr], y[tr], kind="linear", backbone=used, seed=seed)
    from cvkit.metrics import classification_report
    rep = classification_report(y[te], head.predict(feats[te]))

    rng = np.random.default_rng(seed)
    classes = sorted(bank) if bank else sorted(set(labels))   # a word letter needs a test-split image
    word_ok, char_ok, char_total, seg_ok = 0, 0, 0, 0
    sample_line, sample_read = None, ""
    for w in range(n_words):
        truth = [int(c) for c in rng.choice(classes, word_len)]
        line = render_word(truth, seed + w, rng, bank)
        crops, boxes = segment_characters(line)
        seg_ok += int(len(crops) == word_len)
        if len(crops) != word_len:
            char_total += word_len
            continue
        glyphs = [to_glyph(c) for c in crops]
        f, _ = learn.extract_features(glyphs, "torch" if "mobilenet" in used else "classical")
        pred = [int(p) for p in head.predict(f)]
        char_ok += sum(int(a == b) for a, b in zip(pred, truth))
        char_total += word_len
        word_ok += int(pred == truth)
        if sample_line is None:
            sample_line, sample_read = line, "".join(str(p) for p in pred)
            vis = cv2.cvtColor(line, cv2.COLOR_GRAY2BGR)
            for (x, y0, bw, bh), p in zip(boxes, pred):
                cv2.rectangle(vis, (x, y0), (x + bw, y0 + bh), viz.GREEN, 2)
                cv2.putText(vis, str(p), (x, y0 - 4), cv2.FONT_HERSHEY_SIMPLEX, 0.6, viz.RED, 2, cv2.LINE_AA)
            sample_vis = vis
    metrics = {"data_source": source, "is_real_data": "synthetic" not in source, "character_accuracy": round(rep["accuracy"], 4),
               "word_accuracy": round(word_ok / n_words, 4), "n_words": int(n_words),
               "in_word_char_accuracy": round(char_ok / max(char_total, 1), 4),
               "segmentation_exact_pct": round(100 * seg_ok / n_words, 1),
               "n_classes": len(classes), "backbone": used}
    return Result(metrics=metrics, images={"word": sample_vis} if sample_line is not None else {},
                  frames=[sample_vis] if sample_line is not None else [],
                  summary=("" if "synthetic" not in source else "[SMOKE TEST on synthetic data, not a result] ") + f"Character accuracy {metrics['character_accuracy']:.1%}, "
                          f"word accuracy {metrics['word_accuracy']:.1%} ({source}).")
