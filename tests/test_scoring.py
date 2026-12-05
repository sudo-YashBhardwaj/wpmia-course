"""Our numpy scoring must reproduce the author code on the same samples."""

import hashlib
from collections import Counter

import numpy as np
import pytest
from transformers import AutoTokenizer

from simmia.postprocess.process_word import _counter_first_words, _wpmia_record_log_likelihoods
from wpmia.sampler import CONDITIONS
from wpmia.scoring import featurize, membership_scores, truncated_word_loglik, sample_values, word_loglik


class HashEmbedder:
    """Deterministic pseudo-embeddings, same interface for both code paths."""
    def encode(self, words, **_):
        return np.stack([np.random.default_rng(int(hashlib.md5(w.encode()).hexdigest()[:8], 16)).normal(size=16)
                         for w in words])

    def __call__(self, words):
        e = self.encode(words)
        return e / np.linalg.norm(e, axis=1, keepdims=True)


@pytest.fixture(scope="module")
def setup():
    tok = AutoTokenizer.from_pretrained("EleutherAI/pythia-70m")
    rng = np.random.default_rng(0)
    words = ["The", " cat", " sat", " on", " the", " mat", "."]
    vocab = [tok.encode(w) for w in [" cat", " sat", " on", " the", " mat", ".", " dog", " ran", " a", ","]]
    vocab = [v[0] for v in vocab] + [0]  # include eos
    m = 30
    caches = {("x", c): {"tokens": rng.choice(vocab, size=(len(words) - 1, m, 3)).astype(np.int32)}
              for c in CONDITIONS}
    ex = [{"id": "x", "label": 1, "split": "eval", "words": words}]
    feats = featurize(caches, ex, m, tok, HashEmbedder())
    author_samples = {}
    for c in CONDITIONS:
        t = caches[("x", c)]["tokens"]
        author_samples[c] = [Counter(tok.batch_decode(t[p].tolist(), skip_special_tokens=True)).most_common()
                             for p in range(t.shape[0])]
    return feats, words, author_samples


def test_loglik_matches_author(setup):
    feats, words, samples = setup
    (L0, Lnm, Lm), _ = _wpmia_record_log_likelihoods(
        label_results=words[1:], sample_results_by_route=[samples[c] for c in CONDITIONS],
        embedding_model=HashEmbedder(), tau=0.2, exact_match_number=False, start_idx=0)
    ll = {c: word_loglik(sample_values(feats, c, "kernel", 0.2)) for c in CONDITIONS}
    s = membership_scores(ll, feats["offsets"], gamma=1.0, how="sum")
    assert np.allclose([ll[c].sum() for c in CONDITIONS], [L0, Lnm, Lm], rtol=1e-5)
    assert np.isclose(s["WPMIA"][0], (Lnm - Lm) / L0, rtol=1e-5)


@pytest.mark.parametrize("limit", [1, 5, 13, 30])
def test_truncation_matches_author(setup, limit):
    feats, words, samples = setup
    (L0, _, _), _ = _wpmia_record_log_likelihoods(
        label_results=words[1:], sample_results_by_route=[samples[c] for c in CONDITIONS],
        embedding_model=HashEmbedder(), tau=0.2, exact_match_number=False, start_idx=0,
        sample_count_limit=limit)
    ours = truncated_word_loglik(feats["text_id.none"], sample_values(feats, "none", "kernel", 0.2), limit)
    assert np.isclose(ours.sum(), L0, rtol=1e-5)


def test_truncation_is_not_a_random_subset(setup):
    """The kept continuations are the most frequent ones, which over-weights the mode."""
    feats, _, samples = setup
    kept = _counter_first_words(samples["none"][0], sample_count_limit=5)
    full = _counter_first_words(samples["none"][0])
    top = max(full, key=full.get)
    assert kept[top] / 5 >= full[top] / sum(full.values())


def test_prefix_counts_equal_slicing(setup):
    feats, _, _ = setup
    v = sample_values(feats, "member", "kernel", 0.2)
    counts = np.full(v.shape[0], 7)
    assert np.allclose(word_loglik(v, counts), word_loglik(v[:, :7]))


def test_simmia_label_freq_matches_author(setup):
    """SimMIA* label frequency (Laplace smoothing + prefix-match fallback) equals the author's."""
    from simmia.postprocess.process_word import _process_label_word_data
    from wpmia.scoring import simmia_label_freq
    feats, words, samples = setup
    theirs = _process_label_word_data(words[1:], samples["nonmember"], smoothing=True)
    ours = simmia_label_freq(feats["text_id.nonmember"], feats["word_of_text"], feats["label_word"], feats["words"])
    assert np.allclose(ours, theirs)
