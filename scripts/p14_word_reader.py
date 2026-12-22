"""Train a small segmentation-free word reader on real handwriting and test it on unseen words.

    pip install -r requirements-torch.txt pyarrow
    python scripts/p14_word_reader.py            # about 30 minutes on a 4-core runner

Project 14's own reader cuts a word into letters first, so it fails on joined writing. This
experiment reads the whole word with a small CNN + LSTM and CTC loss, trained from scratch. It
does not replace project 14's pipeline, which follows the brief.

No leakage: rows are split in blocks (70% train, 10% validation, 20% test) with ten forms
dropped at each border, then every training image whose spelling occurs in validation or test
is removed, so no test word was seen in training. The epoch is chosen on validation; the test
block is read once. The dataset does not say who wrote which form, so writers cannot be proven
separate. Spellings use the same 28 folded letters as scripts/p14_handwriting.py.
Writes reports/P14_WORD_READER.json.
"""
import argparse
import hashlib
import json
import platform
import subprocess
import sys
import time
from pathlib import Path

import cv2
import numpy as np
import pyarrow.parquet as pq
import torch
from torch import nn

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from projects.m3_deep_vision.p14_arabic_ocr import AHCD_LETTERS, _edit_distance  # noqa: E402
from scripts.p14_handwriting import DATA, FOLD  # noqa: E402

OUT = ROOT / "reports" / "P14_WORD_READER.json"
H, W, SEED, FORM = 32, 144, 0, 24


def split_rows(words):
    """Row indices for train, val and test; ``words`` are folded spellings in file order."""
    n, gap = len(words), 10 * FORM
    a, b = int(0.7 * n) // FORM * FORM, int(0.8 * n) // FORM * FORM
    val, test = list(range(a, b - gap)), list(range(b, n))
    held = {words[i] for i in val + test}
    val = [i for i in val if words[i] not in {words[j] for j in test}]
    return [i for i in range(a - gap) if words[i] not in held], val, test


def to_input(png):
    """Ink bright on black, height 32, mirrored so that time runs in reading order."""
    img = cv2.imdecode(np.frombuffer(png, np.uint8), cv2.IMREAD_GRAYSCALE)
    r = min(H / img.shape[0], W / img.shape[1])
    img = cv2.resize(img, (max(8, round(img.shape[1] * r)), max(8, round(img.shape[0] * r))), interpolation=cv2.INTER_AREA)
    ink = np.clip((np.percentile(img, 95) - img.astype(np.float32)) / max(np.ptp(img), 1), 0, 1)
    out = np.zeros((H, W), np.float32)
    top = (H - ink.shape[0]) // 2
    out[top:top + ink.shape[0], :ink.shape[1]] = ink[:, ::-1]
    return out


class Reader(nn.Module):
    def __init__(self):
        super().__init__()

        def block(i, o, pool):
            return [nn.Conv2d(i, o, 3, padding=1, bias=False), nn.BatchNorm2d(o), nn.ReLU(), nn.MaxPool2d(pool)]
        self.cnn = nn.Sequential(*block(1, 24, 2), *block(24, 48, 2), *block(48, 96, (2, 1)), *block(96, 96, (2, 1)))
        self.drop = nn.Dropout(0.3)
        self.rnn = nn.LSTM(96 * 2, 128, num_layers=2, bidirectional=True, dropout=0.3)
        self.out = nn.Linear(256, len(AHCD_LETTERS) + 1)

    def forward(self, x):
        f = self.cnn(x)                                        # N, 96, 2, 36
        f = f.flatten(1, 2).permute(2, 0, 1)
        return self.out(self.rnn(self.drop(f))[0]).log_softmax(2)


def augment(x):
    """Small random slant, rotation, scale and shift."""
    n = len(x)
    u = lambda s: (torch.rand(n) * 2 - 1) * s                  # noqa: E731
    rot, shear, sx, sy = u(0.07), u(0.35), 1 + u(0.12), 1 + u(0.12)
    theta = torch.stack([torch.stack([sx, shear * H / W + rot * H / W, u(0.05)], 1),
                         torch.stack([-rot * W / H, sy, u(0.08)], 1)], 1)
    grid = nn.functional.affine_grid(theta, x.shape, align_corners=False)
    return nn.functional.grid_sample(x, grid, align_corners=False)


def read(model, x):
    model.eval()
    out = []
    with torch.no_grad():
        for k in range(0, len(x), 256):
            for path in model(x[k:k + 256]).argmax(2).T.tolist():
                out.append([c - 1 for i, c in enumerate(path) if c and (i == 0 or c != path[i - 1])])
    return out


def score(reads, truths):
    d = [_edit_distance(r, t) for r, t in zip(reads, truths)]
    exact, groups = np.array([v == 0 for v in d], float), {}
    for i, t in enumerate(truths):
        groups.setdefault(tuple(t), []).append(exact[i])
    groups = [np.array(g) for g in groups.values()]            # copies of a word are not independent
    boots = []
    for s in range(1000):
        g = [groups[j] for j in np.random.default_rng(s).integers(0, len(groups), len(groups))]
        boots.append(np.concatenate(g).mean())
    return {"n_images": len(d), "n_different_words": len(groups), "word_accuracy": round(float(exact.mean()), 4),
            "word_accuracy_95ci_by_word": [round(float(v), 4) for v in np.percentile(boots, [2.5, 97.5])],
            "character_error_rate": round(sum(d) / sum(len(t) for t in truths), 4)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--epochs", type=int, default=35)
    ap.add_argument("--limit", type=int, help="smoke test: use only this many training images; writes nothing")
    a = ap.parse_args()
    started = time.time()
    torch.manual_seed(SEED)
    index = {c: i for i, c in enumerate(AHCD_LETTERS)}
    table = pq.read_table(DATA)
    words = [s.strip().translate(FOLD) for s in table["label"].to_pylist()]
    parts = [[i for i in p if words[i] and all(c in index for c in words[i])] for p in split_rows(words)]
    if a.limit:
        parts = [p[:a.limit] for p in parts]
    images = [v["bytes"] if isinstance(v, dict) else v for v in table["image"].to_pylist()]
    X = [torch.from_numpy(np.stack([to_input(images[i]) for i in p]))[:, None] for p in parts]
    Y = [[[index[c] for c in words[i]] for i in p] for p in parts]
    print("images", [len(p) for p in parts], round(time.time() - started, 1), "s", flush=True)

    model, batch = Reader(), 64
    steps = -(-len(X[0]) // batch)
    opt = torch.optim.AdamW(model.parameters(), lr=2e-3, weight_decay=1e-3)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, 3e-3, total_steps=a.epochs * steps)
    ctc, best, history = nn.CTCLoss(zero_infinity=True), (9.0, 0, None), []
    for epoch in range(1, a.epochs + 1):
        model.train()
        order, total = torch.randperm(len(X[0])), 0.0
        for k in range(0, len(order), batch):
            ids = order[k:k + batch].tolist()
            logp = model(augment(X[0][ids]))
            t = [Y[0][i] for i in ids]
            loss = ctc(logp, torch.tensor([c + 1 for w in t for c in w]), torch.full((len(ids),), len(logp)),
                       torch.tensor([len(w) for w in t]))
            opt.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            opt.step()
            sched.step()
            total += loss.item()
        v = score(read(model, X[1]), Y[1])
        history.append([epoch, round(total / steps, 3), v["character_error_rate"], v["word_accuracy"]])
        print(*history[-1], round(time.time() - started), "s", flush=True)
        if v["character_error_rate"] < best[0]:
            best = (v["character_error_rate"], epoch, {k: t.clone() for k, t in model.state_dict().items()})
    if a.limit:
        return
    model.load_state_dict(best[2])
    reads = read(model, X[2])

    text = lambda ids: "".join(AHCD_LETTERS[i] for i in ids)   # noqa: E731
    out = {
        "generated_utc": time.strftime("%Y-%m-%d %H:%M UTC", time.gmtime()),
        "commit": subprocess.run(["git", "rev-parse", "HEAD"], cwd=ROOT, capture_output=True, text=True,
                                 check=True).stdout.strip(),
        "data_sha256": hashlib.sha256(DATA.read_bytes()).hexdigest(), "seed": SEED, "torch": torch.__version__,
        "platform": platform.platform(), "seconds": round(time.time() - started), "epochs": a.epochs, "chosen_epoch": best[1],
        "parameters": sum(p.numel() for p in model.parameters()),
        "images": dict(zip(("train", "validation", "test"), map(len, parts))),
        "test_words_seen_in_training": len({words[i] for i in parts[0]} & {words[i] for i in parts[2]}),
        "validation": score(read(model, X[1]), Y[1]), "test": score(reads, Y[2]),
        "limitations": "One dataset of neat, tightly cropped single words from Egyptian writers. Letters that differ by "
                       "hamza, madda or final form count as the same. Writer names are not published, so test writers may "
                       "also appear in training. Not tested on phone photos or running text.",
        "history_epoch_loss_valcer_valacc": history,
        "examples": [{"row": parts[2][n], "truth": text(Y[2][n]), "read_as": text(reads[n])} for n in range(0, len(reads), 40)]}
    OUT.write_text(json.dumps(out, indent=1, ensure_ascii=False), encoding="utf-8")
    print(json.dumps({k: out[k] for k in ("images", "chosen_epoch", "validation", "test", "seconds")}, indent=1))


if __name__ == "__main__":
    main()
