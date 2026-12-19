"""Project 14's word score: what it is drawn from and how many words it rests on."""
import cv2
import numpy as np
import pytest

from cvkit import datasets, learn
from projects.m3_deep_vision import p14_arabic_ocr as P


def _fake_ahcd(n_per_class=8, n_classes=4):
    """A tiny stand-in for AHCD: every image is unique, so its origin can be traced."""
    rng = np.random.default_rng(0)
    images, labels = [], []
    for c in range(n_classes):
        for _ in range(n_per_class):
            img = np.full((32, 32), 245, np.uint8)
            img[6:26, 8 + c:20 + c] = rng.integers(0, 60, (20, 12), dtype=np.uint8)   # an ink blob, unique pixels
            images.append(img)
            labels.append(c)
    return images, labels, [str(c) for c in range(n_classes)]


def _key(img):
    """How an AHCD image looks once it is in the word bank (resized to 48x48)."""
    return cv2.resize(img, (48, 48)).tobytes()


def test_word_glyphs_come_only_from_the_test_split(monkeypatch):
    """Breaks if words are built from the whole set again: then a word can reuse a
    letter the classifier was trained on and the word score is inflated."""
    images, labels, names = _fake_ahcd()
    monkeypatch.setattr(datasets, "ahcd", lambda *a, **k: (images, labels, names))
    banks, original = [], P.render_word

    def spy(truth, seed, rng, bank=None, gap=14):
        banks.append(bank)
        return original(truth, seed, rng, bank, gap)

    monkeypatch.setattr(P, "render_word", spy)
    P.run(n_words=5, word_len=3, seed=0)
    tr, te = learn.split(len(images), 0.25, 0)
    in_bank = {g.tobytes() for glyphs in banks[0].values() for g in glyphs}
    assert in_bank, "the word bank is empty"
    assert in_bank <= {_key(images[i]) for i in te}
    assert not in_bank & {_key(images[i]) for i in tr}


@pytest.mark.parametrize("seed", [0])
def test_default_word_score_rests_on_at_least_200_words(seed, monkeypatch):
    images, labels, names = _fake_ahcd()
    monkeypatch.setattr(datasets, "ahcd", lambda *a, **k: (images, labels, names))
    m = P.run(seed=seed).metrics
    assert m["n_words"] >= 200
