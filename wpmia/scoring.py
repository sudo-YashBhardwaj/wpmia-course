"""From sampled token caches to per-sample similarities and WPMIA scores.

`featurize` decodes each sampled continuation as simmia does: `batch_decode` of the three
new tokens with special tokens skipped, then `simmia.utils.extract_first_word`. It
compares the word with the label word `extract_first_word(words[k])` using
all-MiniLM-L6-v2 cosine similarity and exact string equality. The result is one array
per condition with a row per scored position (all examples stacked; `offsets` marks the
examples) and a column per sample in generation order.

Every estimator, budget, subsample and allocation is then numpy on these arrays.
"""

import json
from pathlib import Path

import numpy as np

from wpmia.sampler import CONDITIONS

EPS = 1e-8
EMBEDDER = "sentence-transformers/all-MiniLM-L6-v2"
EMBEDDER_COMMIT = "1110a243fdf4706b3f48f1d95db1a4f5529b4d41"


def load_caches(dirs, manifest, conditions=CONDITIONS, ids=None):
    """{(example id, condition): npz dict} from shard directories; refuses duplicates and
    mixed configurations, and reports what is missing."""
    found, configs = {}, set()
    wanted = {e["id"] for e in manifest["examples"]} if ids is None else set(ids)
    for d in dirs:
        for f in sorted(Path(d).glob("*.npz")):
            if f.name.endswith(".tmp.npz"):
                continue
            ex_id, cond, _ = f.name.split(".")
            if ex_id not in wanted or cond not in conditions:
                continue
            if (ex_id, cond) in found:
                raise ValueError(f"{ex_id}.{cond} appears in two shard directories")
            with np.load(f) as z:
                data = {k: z[k] for k in z.files}
            meta = json.loads(str(data.pop("meta")))
            configs.add(json.dumps({k: v for k, v in meta["config"].items() if k != "content"}, sort_keys=True))
            data["log"] = meta["log"]
            found[(ex_id, cond)] = data
    if len(configs) > 1:
        raise ValueError(f"caches with different configurations: {configs}")
    return found, (json.loads(configs.pop()) if configs else None)


def complete_examples(caches, manifest, conditions, m):
    """Examples (manifest order) with all conditions sampled to at least m."""
    return [e for e in manifest["examples"]
            if all((e["id"], c) in caches and caches[(e["id"], c)]["tokens"].shape[1] >= m for c in conditions)]


def featurize(caches, examples, m, tokenizer, embed, conditions=CONDITIONS):
    """Per-sample features for `examples`, using the first m samples of each cache.

    `embed(list[str]) -> np.ndarray` returns unit-norm embeddings."""
    from simmia.utils import extract_first_word

    n_pos = [len(e["words"]) - 1 for e in examples]
    offsets = np.concatenate([[0], np.cumsum(n_pos)]).astype(np.int64)
    labels = [extract_first_word(w) for e in examples for w in e["words"][1:]]

    # unique continuations -> decoded text -> first word
    stacks = {c: np.concatenate([caches[(e["id"], c)]["tokens"][:, :m] for e in examples]) for c in conditions}
    allrows = np.concatenate([s.reshape(-1, s.shape[-1]) for s in stacks.values()])
    uniq, inv = np.unique(allrows, axis=0, return_inverse=True)
    inv = inv.reshape(-1)
    texts = tokenizer.batch_decode(uniq.tolist(), skip_special_tokens=True)
    text_vocab, text_of_uniq = np.unique(np.asarray(texts, dtype=object), return_inverse=True)
    first_of_text = [extract_first_word(t) for t in text_vocab]

    words = sorted(set(labels) | set(first_of_text))
    word_index = {w: i for i, w in enumerate(words)}
    emb = embed(words).astype(np.float32)
    label_id = np.array([word_index[w] for w in labels])
    word_of_text = np.array([word_index[w] for w in first_of_text])

    feats = {"offsets": offsets, "m": m, "ids": [e["id"] for e in examples],
             "label": np.array([e["label"] for e in examples]),
             "split": np.array([e["split"] for e in examples]), "text_vocab": text_vocab,
             "word_of_text": word_of_text, "label_word": label_id, "words": np.asarray(words, dtype=object)}
    start = 0
    for c in conditions:
        size = stacks[c].shape[0] * m
        text_id = text_of_uniq[inv[start:start + size]].reshape(-1, m)
        start += size
        wid = word_of_text[text_id]
        feats[f"text_id.{c}"] = text_id.astype(np.int32)
        feats[f"eq.{c}"] = wid == label_id[:, None]
        cos = np.empty(wid.shape, np.float32)
        for a in range(0, len(wid), 2000):  # chunked: [rows, m, dim] would not fit in memory at once
            cos[a:a + 2000] = np.einsum("pd,pmd->pm", emb[label_id[a:a + 2000]], emb[wid[a:a + 2000]])
        feats[f"cos.{c}"] = cos
    return feats


def minilm_embedder(device="cpu"):  # MPS stalls on this workload; CPU encodes ~6k words/s
    from sentence_transformers import SentenceTransformer
    model = SentenceTransformer(EMBEDDER, revision=EMBEDDER_COMMIT, device=device)

    def embed(words):
        return model.encode(words, batch_size=1024, normalize_embeddings=True, show_progress_bar=False)
    return embed


def save_features(path, feats):
    np.savez(path, **{k: np.asarray(v) for k, v in feats.items()})


def load_features(path):
    with np.load(path, allow_pickle=True) as z:
        f = {k: z[k] for k in z.files}
    f["m"] = int(f["m"])
    return f


def sample_values(feats, cond, estimator="kernel", tau=0.2):
    """Per-sample contribution to p-hat: kernel exp((cos-1)/tau), exact match, or (1+cos)/2."""
    if estimator == "kernel":
        return np.exp((feats[f"cos.{cond}"].astype(np.float64) - 1.0) / tau)
    if estimator == "exact":
        return feats[f"eq.{cond}"].astype(np.float64)
    if estimator == "cosine":
        return (1.0 + feats[f"cos.{cond}"].astype(np.float64)) / 2.0
    raise ValueError(estimator)


def word_loglik(values, counts=None):
    """log(eps + p-hat) per position from per-sample values [P, M].

    `counts` [P] uses the first counts[p] samples of row p (generation order)."""
    if counts is None:
        return np.log(EPS + values.mean(axis=1))
    counts = np.asarray(counts)
    csum = np.concatenate([np.zeros((values.shape[0], 1)), np.cumsum(values, axis=1)], axis=1)
    p = csum[np.arange(values.shape[0]), counts] / np.maximum(counts, 1)
    return np.log(EPS + p)


def aggregate(ll, offsets, how="sum", weights=None):
    """Per-example sum (author code) or mean (paper) of per-position values; `weights` [P]
    (0/1) restricts to a subset of positions."""
    w = np.ones_like(ll) if weights is None else weights.astype(np.float64)
    s = np.add.reduceat(ll * w, offsets[:-1])
    if how == "sum":
        return s
    return s / np.add.reduceat(w, offsets[:-1])


def membership_scores(ll, offsets, gamma=1.0, how="sum", weights=None):
    """All Table-3 scores from per-position log-likelihoods {cond: [P]} (higher = member)."""
    L0, Lnm, Lm = (aggregate(ll[c], offsets, how, weights) for c in CONDITIONS)
    with np.errstate(divide="ignore", invalid="ignore"):
        word_nm = ll["nonmember"] / ll["none"]
        word_c = (ll["nonmember"] - gamma * ll["member"]) / ll["none"]
    finite = lambda x: np.nan_to_num(x, nan=0.0, posinf=0.0, neginf=0.0)
    return {
        "LL": L0,
        "NP_seq": finite(Lnm / L0),
        "WPMIA": finite((Lnm - gamma * Lm) / L0),
        "NP_word": aggregate(finite(word_nm), offsets, how, weights),
        "MP_word": aggregate(finite(word_c), offsets, how, weights),
    }


def truncated_word_loglik(text_id, values, limit):
    """Author-code budget ablation (`--sample_count_limit`): keep the `limit` highest-count
    continuations of the full cache (Counter.most_common order, ties by first occurrence)
    instead of a random subset. Returns log(eps + p-hat) per position."""
    out = np.empty(text_id.shape[0])
    for p in range(text_id.shape[0]):
        uniq, first, counts = np.unique(text_id[p], return_index=True, return_counts=True)
        order = np.lexsort((first, -counts))
        kept = np.minimum(counts[order], np.maximum(limit - np.concatenate([[0], np.cumsum(counts[order])[:-1]]), 0))
        val = values[p, first[order]]  # value is a function of the continuation text
        out[p] = np.log(EPS + (kept * val).sum() / kept.sum())
    return out


def simmia_label_freq(text_id, word_of_text, label_word, words, m=None):
    """SimMIA* word frequency of the label, as `_process_word_data(smoothing=True)` computes it.

    Uses first words in Counter.most_common order (ties by first occurrence), a
    prefix-match fallback for the label (first matching word, case-insensitive), and
    Laplace smoothing (+1 per distinct sampled word, +1 for an unmatched label)."""
    out = np.empty(text_id.shape[0])
    for p in range(text_id.shape[0]):
        row = text_id[p] if m is None else text_id[p, :m]
        uniq, first, counts = np.unique(row, return_index=True, return_counts=True)
        order = np.lexsort((first, -counts))
        wc = {}
        for t, c in zip(uniq[order], counts[order]):
            w = word_of_text[t]
            wc[w] = wc.get(w, 0) + int(c)
        lab = label_word[p]
        approx = None
        if lab not in wc:
            ls = str(words[lab]).lower()
            for w in wc:
                ws = str(words[w]).lower()
                if ws.startswith(ls) or ls.startswith(ws):
                    approx = w
                    break
        # author quirk: with no fallback match needed (approx None) the label gets the extra +1
        # even when it was sampled, so a sampled label counts c + 2
        total = sum(wc.values()) + len(wc) + (1 if approx is None else 0)
        if approx is not None:
            out[p] = (wc[approx] + 1) / total
        else:
            out[p] = (wc.get(lab, 0) + (2 if lab in wc else 1)) / total
    return out
