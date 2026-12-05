"""Shared helpers for the analyses: loading features, AUROC over replicates, paired bootstrap."""

import json
from pathlib import Path

import numpy as np
from scipy.stats import rankdata

from wpmia.metrics import bootstrap_index, tpr_at
from wpmia.scoring import load_features


def load(path, manifest="manifests/wikimia32.json"):
    f = load_features(path)
    pair = {e["id"]: e["pair"] for e in json.loads(Path(manifest).read_text())["examples"]}
    f["pair"] = np.array([pair[i] for i in f["ids"]])
    return f


def subset(f, mask):
    """Restrict per-position arrays and per-example fields to examples in `mask`."""
    off = f["offsets"]
    rows = np.concatenate([np.arange(off[i], off[i + 1]) for i in np.flatnonzero(mask)])
    sub = {k: v[rows] for k, v in f.items() if k.split(".")[0] in ("eq", "cos", "text_id")}
    n = np.diff(off)[mask]
    sub.update(offsets=np.concatenate([[0], np.cumsum(n)]), label=f["label"][mask], split=f["split"][mask],
               pair=f["pair"][mask], m=f["m"], ids=np.asarray(f["ids"])[mask])
    return sub


def auroc_rows(S, y):
    """AUROC of each row of S [R, N] (higher = member), ties averaged."""
    S = np.atleast_2d(S)
    r = rankdata(S, axis=1)
    pos = y.astype(bool)
    n1, n0 = pos.sum(), (~pos).sum()
    if n1 == 0 or n0 == 0:
        raise ValueError("AUROC needs both members and non-members")
    return (r[:, pos].sum(1) - n1 * (n1 + 1) / 2) / (n1 * n0)


def summarize(scores, y, groups, ref, n_boot=1000, seed=0):
    """scores: {name: [R, N]} (R replicates). Mean/sd AUROC over replicates, mean TPR@5%FPR,
    and a paired document bootstrap CI of the replicate-averaged AUROC difference to `ref`."""
    out = {}
    boots = {k: [] for k in scores}
    for idx in bootstrap_index(groups, n_boot, seed):
        for k, S in scores.items():
            boots[k].append(auroc_rows(S[:, idx], y[idx]).mean())
    for k, S in scores.items():
        a = auroc_rows(S, y)
        d = np.array(boots[k]) - np.array(boots[ref])
        out[k] = {"auroc": float(a.mean()), "auroc_sd_reps": float(a.std()),
                  "auroc_lo": float(np.percentile(boots[k], 2.5)), "auroc_hi": float(np.percentile(boots[k], 97.5)),
                  "tpr5": float(np.mean([tpr_at(s, y) for s in S])),
                  "delta_vs_" + ref: float(a.mean() - auroc_rows(scores[ref], y).mean()),
                  "delta_lo": float(np.percentile(d, 2.5)), "delta_hi": float(np.percentile(d, 97.5))}
    return out


def permuted(values, rng):
    """Each row's samples in an independent random order (a fresh i.i.d. sequence)."""
    order = np.argsort(rng.random(values.shape), axis=1)
    return np.take_along_axis(values, order, axis=1)
