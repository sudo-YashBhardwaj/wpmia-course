"""Experiment A: coverage vs. precision at a fixed sampling budget.

For a text with n scored positions and budget level b, every design spends exactly
3 * b * n samples:
- scoring all n positions with b samples each, or
- scoring k = round(f * n) positions (f = 1/2 or 1/4) with b*n/k samples each, with
  remainders spread one by one so the total is exact.

Positions are chosen either *stratified* (one random position in each of k equal
blocks of the text) or as the contiguous *suffix* (last k). A scored position always
keeps its full original context, as sampled. Only the choice of which positions to
query, and how often, changes.

We also measure where the evidence sits: the AUROC of the per-position contrast
log p_nm - log p_m, by decile of relative position.

    python -m experiments.coverage --features data/features/p69b_s0_m100.npz --out results/p69b_s0/coverage
"""

import argparse
import json
from pathlib import Path

import numpy as np

from experiments.common import auroc_rows, load, permuted, subset, summarize
from wpmia.sampler import CONDITIONS
from wpmia.scoring import EPS, sample_values

DESIGNS = [("all", 1.0), ("stratified", 0.5), ("suffix", 0.5), ("stratified", 0.25), ("suffix", 0.25)]
# Exploratory, added after seeing the per-position evidence on eval: label as post hoc.
EXPLORATORY = [("prefix", 0.5), ("prefix", 0.25)]


def plan(n, b, design, frac, rng):
    """(positions, counts) for one text."""
    k = n if design == "all" else max(1, int(round(frac * n)))
    if design in ("all", "suffix"):
        pos = np.arange(n - k, n)
    elif design == "prefix":
        pos = np.arange(k)
    elif design == "stratified":
        pos = np.array([rng.choice(block) for block in np.array_split(np.arange(n), k)])
    else:
        raise ValueError(design)
    total = b * n
    counts = np.full(k, total // k)
    counts[rng.permutation(k)[: total % k]] += 1
    return pos, counts


def scores(f, b, design, frac, reps, seed, tau=0.2, gamma=1.0):
    rng = np.random.default_rng(seed)
    V = np.stack([sample_values(f, c, "kernel", tau) for c in CONDITIONS])
    off, M = f["offsets"], V.shape[2]
    out = np.empty((reps, len(off) - 1))
    for r in range(reps):
        Vp = np.stack([permuted(v, rng) for v in V])
        csum = np.concatenate([np.zeros(Vp.shape[:2] + (1,)), np.cumsum(Vp, axis=2)], axis=2)
        for e in range(len(off) - 1):
            pos, cnt = plan(off[e + 1] - off[e], b, design, frac, rng)
            if cnt.max() > M:
                raise ValueError(f"design needs {cnt.max()} samples per position, cache has {M}")
            rows = off[e] + pos
            L = np.log(EPS + csum[:, rows, cnt] / cnt).sum(axis=1)
            out[r, e] = (L[1] - gamma * L[2]) / L[0]
    return out


def evidence_by_position(f, tau=0.2, n_bins=10):
    """AUROC of the per-position contrast, grouped by relative position in the text."""
    ll = {c: np.log(EPS + sample_values(f, c, "kernel", tau).mean(1)) for c in CONDITIONS}
    contrast = ll["member"] - ll["nonmember"]  # higher = member (the score divides by L_0 < 0)
    off = f["offsets"]
    rel = np.concatenate([(np.arange(n) + 0.5) / n for n in np.diff(off)])
    bins = np.minimum((rel * n_bins).astype(int), n_bins - 1)
    ex = np.repeat(np.arange(len(off) - 1), np.diff(off))
    res = []
    for k in range(n_bins):
        sel = bins == k
        s = np.bincount(ex[sel], weights=contrast[sel], minlength=len(off) - 1)
        c = np.bincount(ex[sel], minlength=len(off) - 1)
        ok = c > 0
        res.append({"decile": k, "auroc": float(auroc_rows(s[ok] / c[ok], f["label"][ok])[0]),
                    "mean_contrast": float(contrast[sel].mean())})
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--features", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--reps", type=int, default=20)
    ap.add_argument("--budgets", default="5,10,20")
    a = ap.parse_args()
    f = subset(load(a.features), load(a.features)["split"] == "eval")
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    res = {"n_eval": int(len(f["label"])), "budgets": {}}
    for b in [int(x) for x in a.budgets.split(",")]:
        S = {f"{d}_{fr:g}": scores(f, b, d, fr, a.reps, seed=10 + b) for d, fr in DESIGNS + EXPLORATORY}
        summ = summarize(S, f["label"], f["pair"], ref="all_1")
        res["budgets"][b] = {"queries_total": int(3 * b * f["offsets"][-1]), "summary": summ}
        print(f"== budget b={b} ({res['budgets'][b]['queries_total']} queries on eval)")
        for k, v in summ.items():
            print(f"  {k:<18} AUROC {100*v['auroc']:.1f} ±{100*v['auroc_sd_reps']:.1f}  Δ {100*v['delta_vs_all_1']:+.1f} "
                  f"[{100*v['delta_lo']:+.1f},{100*v['delta_hi']:+.1f}]  TPR@5 {100*v['tpr5']:.1f}", flush=True)
    res["evidence_by_position"] = evidence_by_position(f)
    print("evidence by decile:", [round(100 * r["auroc"], 1) for r in res["evidence_by_position"]])
    (out / "coverage.json").write_text(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
