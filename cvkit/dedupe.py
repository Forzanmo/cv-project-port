"""Duplicate and near-duplicate detection for experimental inputs.

Why this exists
---------------
Public face and leaf datasets are assembled from frame grabs and web scrapes, so
the same picture -- or a re-encode of it -- often appears more than once. If a
duplicate lands in train and its twin lands in test, the test score measures
memorisation, not generalisation, and the number is too high for a reason that
no amount of careful modelling will show up.

Two notions of "the same picture" are needed, because they fail differently:

``exact``  SHA-256 of the file bytes. Catches a file copied twice. Misses a
           re-encode, a resize, or a one-pixel change.
``near``   A 64-bit difference hash (dHash) of the 9x8 grayscale thumbnail: bit
           *i* is set when a pixel is brighter than the one to its right. Two
           images within ``max_distance`` bits are treated as the same picture.
           Resistant to re-encoding and mild resizing, which is what the exact
           hash misses.

dHash is used rather than average hash because it keys on local gradients rather
than global brightness, so it does not collapse every dark or washed-out image
into one bucket -- a real problem on the "hard" deepfake tier, which is dim.

Nothing here deletes a file. The functions return which items to keep, and the
caller drops them from its experiment only; the original archive stays whole.
"""

from __future__ import annotations

import hashlib
from pathlib import Path
from typing import Iterable, Sequence

import cv2
import numpy as np

from .datasets import DATA

HASH_SIZE = 8                 # dHash compares 8 columns across 9 sampled pixels
DEFAULT_MAX_DISTANCE = 3      # bits; 0 = identical thumbnail, 64 = opposite


def dhash(image: np.ndarray, size: int = HASH_SIZE) -> int:
    """64-bit difference hash of a BGR or grayscale image."""
    gray = image if image.ndim == 2 else cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    small = cv2.resize(gray, (size + 1, size), interpolation=cv2.INTER_AREA)
    bits = small[:, 1:] > small[:, :-1]
    out = 0
    for bit in bits.flatten():
        out = (out << 1) | int(bit)
    return out


def hamming(a: int, b: int) -> int:
    return int(bin(a ^ b).count("1"))


def file_sha256(path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def find_duplicates(images: Sequence[np.ndarray], max_distance: int = DEFAULT_MAX_DISTANCE
                    ) -> dict:
    """Group near-duplicate images.

    Returns ``{"keep": [i, ...], "drop": [j, ...], "groups": [[i, j, ...], ...]}``.
    The first index of each group in input order is the one kept, so the result
    does not depend on how the caller shuffled its data.

    Linear scan against group representatives: O(n * groups). Exact for
    ``max_distance == 0`` and in practice stable above it, because a transitive
    chain of near-duplicates is vanishingly rare at a 3-bit threshold on 64 bits.
    """
    hashes = [dhash(im) for im in images]
    reps: list[int] = []            # index of each group's representative
    groups: list[list[int]] = []
    for i, h in enumerate(hashes):
        for g, rep in enumerate(reps):
            if hamming(h, hashes[rep]) <= max_distance:
                groups[g].append(i)
                break
        else:
            reps.append(i)
            groups.append([i])
    keep = sorted(g[0] for g in groups)
    drop = sorted(i for g in groups for i in g[1:])
    return {"keep": keep, "drop": drop,
            "groups": [g for g in groups if len(g) > 1],
            "n_input": len(images), "n_unique": len(groups),
            "n_duplicates": len(drop), "max_distance": int(max_distance)}


def find_duplicate_files(paths: Iterable, max_distance: int = DEFAULT_MAX_DISTANCE) -> dict:
    """:func:`find_duplicates` over files, with the exact-byte check as well.

    ``exact_groups`` lists files whose bytes are identical; ``groups`` lists the
    near-duplicates found on top of those. Unreadable files are reported, not
    skipped silently.
    """
    paths = [Path(p) for p in paths]
    by_sha: dict[str, list[int]] = {}
    images, readable, unreadable = [], [], []
    for i, p in enumerate(paths):
        im = cv2.imread(str(p))
        if im is None:
            unreadable.append(str(p))
            continue
        by_sha.setdefault(file_sha256(p), []).append(len(readable))
        images.append(im)
        readable.append(p)
    res = find_duplicates(images, max_distance)
    res["exact_groups"] = [[str(readable[i]) for i in g] for g in by_sha.values() if len(g) > 1]
    res["n_exact_duplicates"] = sum(len(g) - 1 for g in by_sha.values() if len(g) > 1)
    res["groups"] = [[str(readable[i]) for i in g] for g in res["groups"]]
    res["keep_paths"] = [str(readable[i]) for i in res["keep"]]
    res["drop_paths"] = [str(readable[i]) for i in res["drop"]]
    res["unreadable"] = unreadable
    return res


def cross_class_collisions(images: Sequence[np.ndarray], labels: Sequence[int],
                           max_distance: int = DEFAULT_MAX_DISTANCE) -> dict:
    """Count image pairs that look the same but carry different labels.

    This is a property of the data, not an error to clean away. In the Yonsei
    real/fake set a fake is made by swapping one region of a real face, so a
    fake whose manipulated region is small is genuinely near-identical to its
    source and the two labels are both correct. Deleting such a pair would throw
    away the hardest and most informative examples in the set.

    Reported so a result file can say how much of the task is decided by detail
    too fine for a 64-bit thumbnail hash to see.
    """
    hashes = [dhash(im) for im in images]
    y = [int(v) for v in labels]
    pairs = 0
    involved: set[int] = set()
    for i in range(len(hashes)):
        for j in range(i + 1, len(hashes)):
            if y[i] != y[j] and hamming(hashes[i], hashes[j]) <= max_distance:
                pairs += 1
                involved.update((i, j))
    return {"pairs": pairs, "images_involved": len(involved),
            "max_distance": int(max_distance),
            "note": "different labels, near-identical thumbnails; kept on purpose"}


def _report_path(path) -> str:
    """A path as it may appear in a committed report: relative to the data root.

    An absolute path would publish the machine's folder layout, account name
    included. A path outside the data root keeps only its file name.
    """
    p = Path(path)
    try:
        return p.resolve().relative_to(Path(DATA).resolve()).as_posix()
    except ValueError:
        return p.name


def deduplicate(images: Sequence[np.ndarray], labels: Sequence[int], paths=None,
                max_distance: int = DEFAULT_MAX_DISTANCE, within_class: bool = True):
    """Drop near-duplicates from an experiment's inputs.

    With ``within_class`` (the default) two images are only ever treated as the
    same picture when they also carry the same label. Across labels a
    near-identical pair is a hard example, not a duplicate -- see
    :func:`cross_class_collisions`.

    Returns ``(images, labels, paths_or_None, report)``. ``report`` is the dict
    from :func:`find_duplicates` plus ``dropped_by_class``, so a result file can
    state exactly what was removed and from where.
    """
    if within_class:
        by_class: dict[int, list[int]] = {}
        for i, lab in enumerate(labels):
            by_class.setdefault(int(lab), []).append(i)
        keep_set: set[int] = set()
        groups: list[list[int]] = []
        for lab in sorted(by_class):
            idx = by_class[lab]
            sub = find_duplicates([images[i] for i in idx], max_distance)
            keep_set.update(idx[k] for k in sub["keep"])
            groups += [[idx[k] for k in g] for g in sub["groups"]]
        keep = sorted(keep_set)
        drop = sorted(set(range(len(images))) - keep_set)
        rep = {"keep": keep, "drop": drop, "groups": groups,
               "n_input": len(images), "n_unique": len(keep),
               "n_duplicates": len(drop), "max_distance": int(max_distance),
               "scope": "within class"}
    else:
        rep = find_duplicates(images, max_distance)
        rep["scope"] = "across all images"
        keep = rep["keep"]
    dropped_by_class: dict[int, int] = {}
    for i in rep["drop"]:
        c = int(labels[i])
        dropped_by_class[c] = dropped_by_class.get(c, 0) + 1
    rep["dropped_by_class"] = {str(k): v for k, v in sorted(dropped_by_class.items())}
    if paths is not None:
        rep["dropped_examples"] = [_report_path(paths[i]) for i in rep["drop"][:10]]
    return ([images[i] for i in keep],
            [int(labels[i]) for i in keep],
            ([paths[i] for i in keep] if paths is not None else None),
            rep)
