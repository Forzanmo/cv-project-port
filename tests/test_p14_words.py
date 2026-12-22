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


# --- Real words and a closed-vocabulary lexicon (word_source="real", lexicon=True) ---

# The fake AHCD above has classes 0-3, which are AHCD's first four letters: alef, beh, teh, theh.
ALEF, BEH, TEH, THEH = (P.AHCD_LETTERS[i] for i in range(4))
REAL_WORDS = [BEH + ALEF + BEH, TEH + ALEF + BEH, THEH + ALEF + BEH, BEH + ALEF + TEH,
              ALEF + BEH + ALEF + TEH, THEH + BEH + TEH, BEH + BEH + ALEF + THEH + TEH]


def _word_list(tmp_path, monkeypatch):
    """A frequency list in the FrequencyWords format ("word count", most frequent first).

    Mixed in: a word with a letter the fake AHCD has no glyph for, one too short,
    one too long, one with a non-AHCD letter (teh marbuta), and a repeat. None may
    reach the word list the run uses.
    """
    lines = [f"{w} {1000 - i}" for i, w in enumerate(REAL_WORDS)]
    lines += [f"{ALEF}{P.AHCD_LETTERS[20]}{BEH} 50",             # qaf: no glyph in the fake set
              f"{BEH}{ALEF} 40",                                # 2 letters: too short
              f"{BEH * 7} 30",                                  # 7 letters: too long
              f"{BEH}{ALEF}\u0629 20",                          # teh marbuta is not an AHCD letter
              f"{REAL_WORDS[0]} 10"]                            # a repeat
    path = tmp_path / "ar_test.txt"
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    monkeypatch.setattr(P, "WORD_LIST", path)
    return [tuple(P.AHCD_LETTERS.index(ch) for ch in w) for w in REAL_WORDS]


@pytest.fixture
def fake_real(tmp_path, monkeypatch):
    images, labels, names = _fake_ahcd()
    monkeypatch.setattr(datasets, "ahcd", lambda *a, **k: (images, labels, names))
    monkeypatch.setattr(learn, "BACKBONE", "classical")
    return images, labels, _word_list(tmp_path, monkeypatch)


def _spy_words(monkeypatch):
    """Record each word's letters (reading order) and the bank its glyphs come from."""
    calls, original = [], P.render_word

    def spy(labels, seed, rng, bank=None, gap=14):
        calls.append((list(labels), bank))
        return original(labels, seed, rng, bank, gap)

    monkeypatch.setattr(P, "render_word", spy)
    return calls


def test_load_word_list_keeps_only_ahcd_spellable_words_by_frequency(fake_real):
    *_, lexicon = fake_real
    got = P.load_word_list(n=2000, letters=range(4))
    assert got == lexicon
    assert P.load_word_list(n=3, letters=range(4)) == lexicon[:3]


def test_real_mode_words_come_only_from_the_word_list(fake_real, monkeypatch):
    *_, lexicon = fake_real
    calls = _spy_words(monkeypatch)
    m = P.run(n_words=40, seed=0, word_source="real").metrics
    assert len(calls) == 40
    # render_word lays a word out right-to-left, so it gets the letters reversed
    assert all(tuple(labels[::-1]) in set(lexicon) for labels, _ in calls)
    assert m["word_source"] == "real" and m["lexicon_size"] == len(lexicon)


def test_lexicon_off_leaves_the_result_unchanged(fake_real):
    # Random strings, the default: the exact numbers the code gave before word_source
    # and lexicon existed (fake AHCD, classical backbone, seed 0).
    m = P.run(seed=0, tight_crop=False).metrics
    assert (m["character_accuracy"], m["word_accuracy"], m["in_word_char_accuracy"],
            m["segmentation_exact_pct"]) == (0.375, 0.01, 0.25, 100.0)
    assert "word_accuracy_lexicon" not in m and m["word_source"] == "random"
    m = P.run(n_words=30, word_len=3, seed=1, tight_crop=False).metrics
    assert (m["character_accuracy"], m["word_accuracy"], m["in_word_char_accuracy"]) == (0.5, 0.0, 0.2889)
    # Real words: turning the lexicon on adds a metric and changes none of the others.
    off = P.run(n_words=40, seed=0, word_source="real").metrics
    on = P.run(n_words=40, seed=0, word_source="real", lexicon=True).metrics
    assert "word_accuracy_lexicon" not in off
    assert {k: v for k, v in on.items() if k not in ("word_accuracy_lexicon", "lexicon")} == off


def test_lexicon_on_never_returns_a_word_outside_the_list(fake_real, monkeypatch):
    *_, lexicon = fake_real
    snapped, original = [], P.snap_to_lexicon

    def spy(read, probs, lex):
        out = original(read, probs, lex)
        snapped.append(out)
        return out

    monkeypatch.setattr(P, "snap_to_lexicon", spy)
    m = P.run(n_words=40, seed=0, word_source="real", lexicon=True).metrics
    assert snapped and all(tuple(w) in set(lexicon) for w in snapped)
    assert m["lexicon"] == f"closed vocabulary, {len(lexicon)}-word lexicon"


def test_snap_to_lexicon_uses_edit_distance_then_the_letter_probabilities():
    lex = [(1, 0, 1), (2, 0, 1), (3, 3, 3)]
    flat = np.full((3, 4), 0.25)
    assert P.snap_to_lexicon([1, 0, 1], flat, lex) == (1, 0, 1)          # exact match
    assert P.snap_to_lexicon([1, 0, 3], flat, lex) == (1, 0, 1)          # distance 1 beats 2
    # [0, 0, 1] is one edit from both (1,0,1) and (2,0,1): the classifier's
    # probabilities for the first letter decide.
    probs = np.array([[0.4, 0.1, 0.5, 0.0], [1, 0, 0, 0], [0, 1, 0, 0]], float)
    assert P.snap_to_lexicon([0, 0, 1], probs, lex) == (2, 0, 1)
    probs[0] = [0.4, 0.5, 0.1, 0.0]
    assert P.snap_to_lexicon([0, 0, 1], probs, lex) == (1, 0, 1)


def test_real_word_glyphs_come_only_from_the_test_split(fake_real, monkeypatch):
    images, labels, _ = fake_real
    calls = _spy_words(monkeypatch)
    P.run(n_words=20, seed=0, word_source="real", lexicon=True)
    tr, te = learn.split(len(images), 0.25, 0)
    in_bank = {g.tobytes() for glyphs in calls[0][1].values() for g in glyphs}
    assert in_bank and in_bank <= {_key(images[i]) for i in te}
    assert not in_bank & {_key(images[i]) for i in tr}


def test_real_mode_without_the_word_list_says_where_to_get_it(tmp_path, monkeypatch):
    images, labels, names = _fake_ahcd()
    monkeypatch.setattr(datasets, "ahcd", lambda *a, **k: (images, labels, names))
    monkeypatch.setattr(P, "WORD_LIST", tmp_path / "missing.txt")
    with pytest.raises(FileNotFoundError, match="FrequencyWords"):
        P.run(n_words=5, seed=0, word_source="real")
    P.run(n_words=5, seed=0)                       # random strings need no word list


def test_letters_cut_from_a_word_are_trimmed_like_the_training_letters(fake_real):
    """The segmenter's box is looser than the ink; untrimmed, the classifier saw letters at another scale."""
    old, new = P.run(seed=0, tight_crop=False).metrics, P.run(seed=0).metrics
    assert new["tight_crop"] is True and old["tight_crop"] is False
    assert new["character_accuracy"] == old["character_accuracy"]          # the classifier itself is unchanged
    assert new["segmentation_exact_pct"] == old["segmentation_exact_pct"]
    assert new["in_word_char_accuracy"] > old["in_word_char_accuracy"]


def test_error_rates_agree_with_the_accuracies(fake_real):
    m = P.run(seed=0).metrics
    assert m["word_error_rate"] == pytest.approx(1 - m["word_accuracy"], abs=1e-4)
    # edit distance can only be kinder than position-by-position comparison
    assert 0 <= m["character_error_rate"] <= 1 - m["in_word_char_accuracy"] + 1e-4
