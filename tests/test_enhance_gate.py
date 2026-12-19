"""The shared enhancement stage must leave well-exposed frames alone.

The robustness table showed it hurting clean and sunny frames (projects 4, 6, 7,
9, 16) while helping dark and flat ones. These tests pin the gate: dark or flat
frames are enhanced, normal ones pass through untouched unless forced.
"""
import numpy as np

from cvkit import harsh, synth


def _court():
    return synth.court_photo(seed=0)[0] if isinstance(synth.court_photo(seed=0), tuple) \
        else synth.court_photo(seed=0)


def test_well_exposed_frame_is_returned_unchanged():
    img = synth.document_photo(seed=0)
    img = img[0] if isinstance(img, tuple) else img
    assert not harsh.needs_enhancement(img)
    assert np.array_equal(harsh.enhance(img), img)


def test_bright_sunny_frame_is_not_enhanced():
    img = synth.document_photo(seed=0)
    img = img[0] if isinstance(img, tuple) else img
    sunny = harsh.degrade(img, "harsh_sun", 1)
    assert np.array_equal(harsh.enhance(sunny), sunny)


def test_dark_frame_is_enhanced():
    img = synth.document_photo(seed=0)
    img = img[0] if isinstance(img, tuple) else img
    night = harsh.degrade(img, "night", 1)
    assert harsh.needs_enhancement(night)
    assert not np.array_equal(harsh.enhance(night), night)


def test_flat_frame_is_enhanced():
    img = _court()
    flat = harsh.degrade(img, "low_contrast", 1)
    assert harsh.needs_enhancement(flat)
    assert not np.array_equal(harsh.enhance(flat), flat)


def test_force_enhances_any_frame():
    img = synth.document_photo(seed=0)
    img = img[0] if isinstance(img, tuple) else img
    assert not np.array_equal(harsh.enhance(img, force=True), img)


def test_clip_is_enhanced_all_or_nothing():
    """One decision per clip: a clip whose frames straddle the threshold must
    not flicker between enhanced and raw frames (MOG2 reads that as motion)."""
    img = synth.document_photo(seed=0)
    img = img[0] if isinstance(img, tuple) else img
    dark = harsh.degrade(img, "night", 1)
    clip = [img, dark, img, dark, dark]
    out = harsh.enhance_clip(clip)
    changed = [not np.array_equal(a, b) for a, b in zip(clip, out)]
    assert all(changed) or not any(changed)


def test_full_strength_is_not_gated():
    """'full' exists for mixed sun/shade frames, which are usually neither dark
    nor flat, so the gate must not skip it."""
    img = synth.document_photo(seed=0)
    img = img[0] if isinstance(img, tuple) else img
    shadow = harsh.degrade(img, "shadow", 1)
    assert not np.array_equal(harsh.enhance(shadow, "full"), shadow)
