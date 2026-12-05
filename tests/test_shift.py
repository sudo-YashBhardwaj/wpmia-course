"""The digit-position ablation drops exactly the right rows and keeps the rest aligned."""

import numpy as np
import pytest

from experiments.shift import digit_positions, keep_positions, wpmia
from wpmia.sampler import CONDITIONS


def toy(rng, words_per_text):
    n = [len(w) - 1 for w in words_per_text]  # first word never scored
    P = sum(n)
    f = {f"cos.{c}": rng.uniform(0.2, 1.0, (P, 8)).astype(np.float32) for c in CONDITIONS}
    f.update({f"eq.{c}": rng.random((P, 8)) < 0.3 for c in CONDITIONS})
    f["offsets"] = np.concatenate([[0], np.cumsum(n)])
    f["ids"] = np.array([f"t{i}" for i in range(len(n))])
    examples = {f"t{i}": {"words": w} for i, w in enumerate(words_per_text)}
    return f, examples


def test_digit_positions_skip_first_word_and_flag_digits():
    f, ex = toy(np.random.default_rng(0), [["In", " 2023", " the", " war"], ["1999", " was", " a", " 5th"]])
    assert digit_positions(f, ex).tolist() == [True, False, False, False, False, True]


def test_keep_positions_matches_masked_score():
    rng = np.random.default_rng(1)
    words = [["A"] + [f" w{j}" if rng.random() < 0.8 else " x" for j in range(rng.integers(3, 9))] for _ in range(12)]
    f, ex = toy(rng, words)
    keep = rng.random(f["offsets"][-1]) < 0.7
    for e in range(len(words)):  # every text keeps at least one position
        keep[f["offsets"][e]] = True
    g = keep_positions(f, keep)
    assert g["offsets"][-1] == keep.sum()
    assert np.allclose(wpmia(g, np.ones(keep.sum(), bool)), wpmia(f, keep))


def test_keep_positions_refuses_to_empty_a_text():
    f, _ = toy(np.random.default_rng(2), [["A", " b", " c"], ["D", " e"]])
    with pytest.raises(ValueError):
        keep_positions(f, np.array([True, True, False]))


def test_digit_positions_refuse_misaligned_words():
    f, ex = toy(np.random.default_rng(3), [["A", " b", " c"]])
    ex["t0"]["words"] = ["A", " b"]
    with pytest.raises(ValueError):
        digit_positions(f, ex)
