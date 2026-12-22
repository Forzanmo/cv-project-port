"""Project 14 -- Arabic OCR Character/Word Classifier (Tier 3).

Binarise -> connected-component character segmentation -> frozen-feature
classifier on each character. Stretch done: chain it into a word reader and
report word-level accuracy, not just character-level.

With real AHCD in ``data/ahcd`` the classifier trains on genuine handwritten
Arabic letters. Without it a synthetic glyph alphabet stands in, and the metrics
say so. Words are rendered by placing glyphs on a line, so segmentation and the
word-level reader are exercised either way.

Which words are read (``word_source``)
--------------------------------------
* ``"random"`` (default, the headline result): random strings of ``word_len``
  letters. No language model can help here, so it measures the reader alone.
* ``"real"``: real Arabic words from a frequency list (FrequencyWords
  ``ar_50k.txt``, OpenSubtitles 2018, CC-BY-SA-4.0; see docs/DATASET_REGISTER.md),
  kept only if spelled entirely with AHCD's 28 letters and 3-6 letters long, the
  ``lexicon_size`` most frequent of them. Each letter is drawn as an isolated AHCD
  glyph, so these are real spellings, not real connected handwriting.

``lexicon=True`` (real words only) snaps each word read to the nearest word in
that same list by edit distance, ties broken by the classifier's letter
probabilities. It is reported separately as ``word_accuracy_lexicon``, a
closed-vocabulary score: every test word is in the lexicon by construction.
Nothing in it is tuned on the test words.
"""
from __future__ import annotations

import cv2
import numpy as np

from cvkit import classical, datasets, learn, viz
from cvkit.registry import Param, Result, register

# AHCD's 28 classes in label order (CSV labels 1..28 are loaded as 0..27):
# alef, beh, teh, theh, jeem, hah, khah, dal, thal, reh, zain, seen, sheen, sad,
# dad, tah, zah, ain, ghain, feh, qaf, kaf, lam, meem, noon, heh, waw, yeh.
AHCD_LETTERS = "ابتثجحخدذرزسشصضطظعغفقكلمنهوي"
assert len(AHCD_LETTERS) == 28
WORD_LIST = datasets.DATA / "wordlists" / "ar_50k.txt"
WORD_LIST_SOURCE = ("FrequencyWords ar_50k.txt (github.com/hermitdave/FrequencyWords, content/2018/ar, "
                    "OpenSubtitles 2018), CC-BY-SA-4.0")


def load_word_list(n=2000, letters=range(28), min_len=3, max_len=6, path=None):
    """The ``n`` most frequent words spelled only with the given AHCD letters.

    Returns label tuples in reading order, most frequent first. The file is the
    FrequencyWords format: one ``word count`` per line, already sorted by count.
    """
    path = path or WORD_LIST
    if not path.exists():
        raise FileNotFoundError(
            f"{path} not found. word_source='real' needs the Arabic frequency list: download "
            "content/2018/ar/ar_50k.txt from github.com/hermitdave/FrequencyWords (CC-BY-SA-4.0) to "
            "data/wordlists/ar_50k.txt (see docs/DATASET_REGISTER.md).")
    index = {AHCD_LETTERS[i]: i for i in letters}
    out, seen = [], set()
    with open(path, encoding="utf-8") as fh:
        for line in fh:
            parts = line.split()
            if not parts:
                continue
            word = parts[0]
            if not min_len <= len(word) <= max_len or any(ch not in index for ch in word):
                continue
            labels = tuple(index[ch] for ch in word)
            if labels not in seen:
                seen.add(labels)
                out.append(labels)
                if len(out) == n:
                    break
    return out


def _edit_distance(a, b):
    prev = list(range(len(b) + 1))
    for i, x in enumerate(a, 1):
        cur = [i]
        for j, y in enumerate(b, 1):
            cur.append(min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (x != y)))
        prev = cur
    return prev[-1]


def snap_to_lexicon(read, probs, lexicon):
    """Nearest lexicon word to ``read`` by edit distance.

    ``probs[i, c]`` is the classifier's probability that letter ``i`` of the word
    read is class ``c``. Ties go to the candidate whose letters the classifier
    found most likely (sum of log-probabilities, same-length candidates only), and
    any tie left after that to the more frequent word (earlier in ``lexicon``).
    """
    best, best_key = None, None
    logp = np.log(np.asarray(probs, float) + 1e-12)
    for rank, cand in enumerate(lexicon):
        d = _edit_distance(read, cand)
        score = (float(sum(logp[i, c] for i, c in enumerate(cand))) if len(cand) == len(read)
                 else -np.inf)
        key = (d, -score, rank)
        if best_key is None or key < best_key:
            best, best_key = tuple(cand), key
    return best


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
            Param("word_len", "integer", "Characters per word (random strings only)", default=4),
            Param("seed", "integer", "Seed", default=0),
            Param("word_source", "string", "random: random letter strings (headline); real: Arabic words "
                  "from a frequency list (needs data/wordlists/ar_50k.txt)", default="random"),
            Param("tight_crop", "boolean", "Trim each segmented letter to its ink, as the training letters are",
                  default=True),
            Param("lexicon", "boolean", "Real words only: also score with a closed-vocabulary lexicon",
                  default=False),
            Param("lexicon_size", "integer", "Real words only: how many of the most frequent words",
                  default=2000)],
)
def run(n_words=200, word_len=4, seed=0, word_source="random", tight_crop=True,
        lexicon=False, lexicon_size=2000) -> Result:
    if word_source not in ("random", "real"):
        raise ValueError(f"word_source must be 'random' or 'real', not {word_source!r}")
    if lexicon and word_source != "real":
        # A lexicon of random strings would have to be built from the test words themselves.
        raise ValueError("lexicon=True needs word_source='real'")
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
    if word_source == "real":
        # Only words whose every letter has a test-split glyph; with real AHCD that is all 28.
        lex = load_word_list(lexicon_size, letters=classes)
        if not lex:
            raise ValueError(f"no word in {WORD_LIST} can be spelled with the available letters")
        picks = rng.choice(len(lex), size=n_words, replace=n_words > len(lex))
        words = [list(lex[int(i)]) for i in picks]
    word_ok, char_ok, char_total, seg_ok, lex_ok, edits = 0, 0, 0, 0, 0, 0
    sample_line, sample_read = None, ""
    for w in range(n_words):
        if word_source == "real":
            truth = words[w]
            # Arabic reads right to left: lay the word out that way, and read the
            # segmenter's left-to-right crops back in reverse.
            line = render_word(truth[::-1], seed + w, rng, bank)
        else:
            truth = [int(c) for c in rng.choice(classes, word_len)]
            line = render_word(truth, seed + w, rng, bank)
        n_letters = len(truth)
        crops, boxes = segment_characters(line)
        seg_ok += int(len(crops) == n_letters)
        edits += n_letters          # an unread word costs every letter; a read one is corrected below
        if len(crops) != n_letters:
            char_total += n_letters
            continue
        # The segmenter's box comes from a dilated mask, so it is looser than the ink. The
        # classifier learned ink-tight letters; without this trim it sees smaller ones.
        glyphs = [normalise(c) if tight_crop else to_glyph(c) for c in crops]
        f, _ = learn.extract_features(glyphs, "torch" if "mobilenet" in used else "classical")
        pred = [int(p) for p in head.predict(f)]
        if word_source == "real":
            pred = pred[::-1]
        char_ok += sum(int(a == b) for a, b in zip(pred, truth))
        edits -= n_letters - _edit_distance(pred, truth)
        char_total += n_letters
        word_ok += int(pred == truth)
        if lexicon:
            probs = np.zeros((n_letters, len(AHCD_LETTERS) if real else max(classes) + 1))
            p = head.predict_proba(f)
            # predict_proba's columns follow the fitted model's own class order
            probs[:, [int(c) for c in head.model.classes_]] = p[::-1] if word_source == "real" else p
            lex_ok += int(list(snap_to_lexicon(pred, probs, lex)) == truth)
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
               "character_error_rate": round(edits / max(char_total, 1), 4),
               "word_error_rate": round(1 - word_ok / n_words, 4),
               "error_rate_definition": "edit distance over letters; a word whose segmentation fails is not read "
                                        "and counts every letter as an error",
               "n_train_letters": int(len(tr)), "n_test_letters": int(len(te)),
               "tight_crop": bool(tight_crop),
               "n_classes": len(classes), "backbone": used, "word_source": word_source}
    words_note = "random letter strings"
    if word_source == "real":
        metrics["lexicon_size"] = len(lex)
        metrics["word_list"] = WORD_LIST_SOURCE
        words_note = f"real words, {len(lex)} most frequent spellable with AHCD letters"
        if lexicon:
            metrics["word_accuracy_lexicon"] = round(lex_ok / n_words, 4)
            metrics["lexicon"] = f"closed vocabulary, {len(lex)}-word lexicon"
    summary = (("" if "synthetic" not in source else "[SMOKE TEST on synthetic data, not a result] ")
               + f"Character accuracy {metrics['character_accuracy']:.1%}, "
               f"word accuracy {metrics['word_accuracy']:.1%} ({source}")
    summary += ")." if word_source == "random" else f"; {words_note})."
    if lexicon:
        summary += (f" With a closed-vocabulary {len(lex)}-word lexicon: "
                    f"{metrics['word_accuracy_lexicon']:.1%}.")
    return Result(metrics=metrics, images={"word": sample_vis} if sample_line is not None else {},
                  frames=[sample_vis] if sample_line is not None else [],
                  summary=summary)
