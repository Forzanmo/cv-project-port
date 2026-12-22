"""The word reader's split must not leak; needs torch and pyarrow, so it skips without them."""
import pytest

pytest.importorskip("torch")
pytest.importorskip("pyarrow")


def test_no_validation_or_test_word_is_in_training():
    from scripts.p14_word_reader import FORM, split_rows
    words = [f"w{(i // FORM) * 6 + i % 6}" for i in range(FORM * 200)]
    words[-1] = words[0]                                       # a test word that also occurs early on
    train, val, test = (set(p) for p in split_rows(words))
    spell = [{words[i] for i in p} for p in (train, val, test)]
    assert train and val and test and 0 not in train
    assert not (spell[0] & spell[1] or spell[0] & spell[2] or spell[1] & spell[2])
    assert max(train) + 10 * FORM <= min(val) and max(val) + 10 * FORM < min(test) + 1
