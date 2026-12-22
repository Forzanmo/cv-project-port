"""Score project 14's word reader on real handwritten Arabic words.

    pip install pyarrow          # only this script needs it
    python scripts/p14_handwriting.py

Data: Egyptian Handwriting Dataset, set 1 (OmarMDiab, CC BY 4.0): 11,216 word images by 89
Egyptian writers. Nothing is trained or tuned on it. The reader is the one project 14 reports
on, trained on AHCD's isolated letters, so its training writers are not these writers.

The same words are also composed from held-out AHCD letters and read by the same code, so the
difference between the two columns is the difference between composed words and handwriting.
The reader is not told how long a word is. Writes reports/P14_HANDWRITING.json.
"""
import hashlib
import json
import os
import platform
import subprocess
import sys
import time
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
DATA = ROOT / "data" / "egyptian_handwriting" / "egy_handwriting_dataset_set1.parquet"
OUT = ROOT / "reports" / "P14_HANDWRITING.json"
N_WORDS, N_LEXICON_WORDS, SEED = 1000, 300, 0
# AHCD has 28 classes: letters that differ only by hamza, madda or final form are folded onto them.
FOLD = str.maketrans({"أ": "ا", "إ": "ا", "آ": "ا", "ى": "ي", "ئ": "ي", "ؤ": "و", "ة": "ه"})


def ink_crop(img, p14):
    """Project 14's normalisation: trim to the ink, pad to a square."""
    from cvkit import classical
    ys, xs = np.where(classical.otsu(img, invert=True) > 0)
    return p14.to_glyph(img[ys.min():ys.max() + 1, xs.min():xs.max() + 1] if ys.size else img)


def score(reads, truths):
    from projects.m3_deep_vision.p14_arabic_ocr import _edit_distance
    d = [_edit_distance(r, t) for r, t in zip(reads, truths)]
    letters = sum(len(t) for t in truths)
    exact = np.array([x == 0 for x in d], float)
    boots = [exact[np.random.default_rng(i).integers(0, len(d), len(d))].mean() for i in range(1000)]
    return {"n_words": len(d), "n_letters": letters, "word_accuracy": round(float(exact.mean()), 4),
            "word_accuracy_95ci": [round(float(v), 4) for v in np.percentile(boots, [2.5, 97.5])],
            "word_error_rate": round(1 - float(exact.mean()), 4), "character_error_rate": round(sum(d) / letters, 4),
            "pieces_match_letters_pct": round(100 * float(np.mean([len(r) == len(t) for r, t in zip(reads, truths)])), 1),
            "mean_letters": round(letters / len(d), 2), "mean_pieces": round(float(np.mean([len(r) for r in reads])), 2)}


def main():
    os.environ.setdefault("CVKIT_BACKBONE_STRICT", "1")
    import pyarrow.parquet as pq

    from cvkit import datasets, learn
    from projects.m3_deep_vision import p14_arabic_ocr as p14
    started = time.time()
    table = pq.read_table(DATA)
    index = {c: i for i, c in enumerate(p14.AHCD_LETTERS)}
    raw_labels = [s.strip() for s in table["label"].to_pylist()]
    folded = [s.translate(FOLD) for s in raw_labels]
    usable = [i for i, s in enumerate(folded) if s and all(c in index for c in s)]
    rng = np.random.default_rng(SEED)
    pick = sorted(int(i) for i in rng.choice(usable, N_WORDS, replace=False))
    truths = [[index[c] for c in folded[i]] for i in pick]

    # the reader of p14_arabic_ocr.run: same letters, split, features and head
    images, labels, _ = datasets.ahcd(80, SEED)
    images = [cv2.resize(i, (48, 48)) for i in images]
    tr, te = learn.split(len(images), 0.25, SEED)
    feats, used = learn.extract_features([ink_crop(i, p14) for i in images])
    y = np.asarray(labels)
    head = learn.fit_head(feats[tr], y[tr], kind="linear", backbone=used, seed=SEED)
    letter_accuracy = float((head.predict(feats[te]) == y[te]).mean())
    bank = {}
    for i in te:
        bank.setdefault(labels[i], []).append(images[i])

    def read(lines):
        crops = [p14.segment_characters(line)[0][::-1] for line in lines]       # right to left
        f, _ = learn.extract_features([ink_crop(c, p14) for cs in crops for c in cs])
        prob = np.zeros((len(f), 28))
        prob[:, [int(c) for c in head.model.classes_]] = head.predict_proba(f)
        out, k = [], 0
        for cs in crops:
            p = prob[k:k + len(cs)]
            k += len(cs)
            out.append(([int(v) for v in p.argmax(1)] if len(cs) else [], p))
        return out

    def image(i):
        v = table["image"][i].as_py()
        return cv2.imdecode(np.frombuffer(v["bytes"] if isinstance(v, dict) else v, np.uint8), cv2.IMREAD_GRAYSCALE)

    sets = {"handwritten": read([image(i) for i in pick]),
            "composed": read([p14.render_word(t[::-1], SEED + n, rng, bank) for n, t in enumerate(truths)])}
    print("read", round(time.time() - started, 1), "s", flush=True)
    vocabulary = sorted({tuple(index[c] for c in folded[i]) for i in usable})
    result = {}
    for name, got in sets.items():
        reads = [g[0] for g in got]
        result[name] = score(reads, truths)
        n = N_LEXICON_WORDS
        hits = sum(list(p14.snap_to_lexicon(r, p, vocabulary)) == t if r else False
                   for (r, p), t in zip(got[:n], truths[:n]))
        result[name]["closed_vocabulary"] = {"n_words": n, "vocabulary": len(vocabulary), "word_accuracy": round(hits / n, 4)}
    strict = [n for n, i in enumerate(pick) if all(c in index for c in raw_labels[i])]
    result["handwritten"]["labels_needing_no_folding"] = score([sets["handwritten"][n][0] for n in strict],
                                                                [truths[n] for n in strict])
    text = lambda ids: "".join(p14.AHCD_LETTERS[i] for i in ids)                 # noqa: E731
    pairs = [{"row": pick[n], "label": raw_labels[pick[n]], "read_as": text(sets["handwritten"][n][0]),
              "composed_read_as": text(sets["composed"][n][0])} for n in range(len(pick))]
    ok = [n for n in range(len(pick)) if sets["handwritten"][n][0] == truths[n]]
    out = {
        "generated_utc": time.strftime("%Y-%m-%d %H:%M UTC", time.gmtime()),
        "commit": subprocess.run(["git", "rev-parse", "HEAD"], cwd=ROOT, capture_output=True, text=True,
                                 check=True).stdout.strip(),
        "data": {"name": "Egyptian Handwriting Dataset, set 1", "licence": "CC BY 4.0",
                 "source": "https://huggingface.co/datasets/OmarMDiab/Egyptian-Handwriting-Dataset",
                 "revision": "e84a1fca72c4bfb7c8e1ab9575eb65f4c219d1a1", "bytes": DATA.stat().st_size,
                 "sha256": hashlib.sha256(DATA.read_bytes()).hexdigest(), "images": len(raw_labels),
                 "images_with_usable_labels": len(usable), "sampled": N_WORDS, "seed": SEED},
        "training_data": "AHCD isolated letters only; no image from this dataset was used to train or tune",
        "label_folding": "hamza, madda, alef maqsura and teh marbuta are folded onto AHCD's 28 letters; words with a "
                         "standalone hamza are excluded",
        "isolated_letter_accuracy": round(letter_accuracy, 4), "results": result,
        "successes": [pairs[n] for n in ok[:10]], "failures": [pairs[n] for n in range(len(pick)) if n not in set(ok)][:10],
        "limitations": "The file has no writer identifiers, and each word was written by one writer four times, so a "
                       "writer-disjoint split inside it cannot be built and the interval treats repeats as independent.",
        "versions": {"python": platform.python_version(), "backbone": used}, "seconds": round(time.time() - started, 1)}
    OUT.write_text(json.dumps(out, indent=1, ensure_ascii=False), encoding="utf-8")
    sys.stdout.reconfigure(encoding="utf-8")
    print(json.dumps({k: out[k] for k in ("isolated_letter_accuracy", "results", "successes", "failures", "seconds")},
                     indent=1, ensure_ascii=False))


if __name__ == "__main__":
    main()
