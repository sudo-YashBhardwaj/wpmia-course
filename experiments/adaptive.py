"""Experiment B: two-stage adaptive allocation of the WPMIA sampling budget.

Every policy spends exactly 3 * n_pos * M_u samples on a text, pilot included:
- uniform: M_u samples per (condition, position);
- variability / influence: a pilot of m0 per unit, then the rest allocated by
  wpmia.allocation (at least `n_min` fresh samples per unit). The score uses only the
  fresh post-pilot samples;
- random: the influence policy's counts, shuffled across the text's units (same
  non-uniformity, no information);
- influence_pooled (diagnostic): influence counts, with the pilot pooled into the estimate.

Simulation: each replicate puts every unit's cached samples in a fresh random order (an
i.i.d. sequence), reveals the first m0 as the pilot, then the next n_ci. A policy never
sees unrevealed samples, logits or labels. Policy hyperparameters (m0, kappa) are chosen
on `dev` by a label-free precision criterion. The criterion is split-half: the policy
draws from samples 0-49 and is scored against an independent estimate from samples
50-99.

    python -m experiments.adaptive --features data/features/p69b_s0_m100.npz --out results/p69b_s0/adaptive
"""

import argparse
import itertools
import json
from pathlib import Path

import numpy as np

from experiments.common import auroc_rows, load, permuted, subset, summarize
from wpmia.allocation import allocate, policy_weights
from wpmia.sampler import CONDITIONS
from wpmia.scoring import EPS, sample_values

POLICIES = ("uniform", "random", "variability", "influence", "influence_pooled")


def scores_one_rep(V, off, M_u, m0, kappa, rng, n_min=1, gamma=1.0, policies=POLICIES):
    """WPMIA score of every text under each policy, for one random order of the samples.

    V: [3, P, Mtot] kernel values in revealed order. Returns {policy: [N]}."""
    _, P, Mtot = V.shape
    csum = np.concatenate([np.zeros((3, P, 1)), np.cumsum(V, axis=2)], axis=2)
    rows = np.arange(P)
    p = {"uniform": csum[:, :, M_u] / M_u}
    counts = {k: np.zeros((3, P), np.int64) for k in ("variability", "influence", "random")}
    for e in range(len(off) - 1):
        a, b = off[e], off[e + 1]
        n = b - a
        budget = 3 * n * (M_u - m0)
        need_influence = bool(set(policies) & {"influence", "random", "influence_pooled"})
        for pol in ("variability", "influence"):
            if pol not in policies and not (pol == "influence" and need_influence):
                continue
            w = policy_weights(V[:, a:b, :m0], pol, kappa, gamma)
            counts[pol][:, a:b] = allocate(w.ravel(), budget, n_min, Mtot - m0).reshape(3, n)
        counts["random"][:, a:b] = rng.permutation(counts["influence"][:, a:b].ravel()).reshape(3, n)
    for pol in set(policies) & {"variability", "influence", "random"}:
        c = counts[pol]
        p[pol] = np.stack([(csum[k, rows, m0 + c[k]] - csum[k, rows, m0]) / c[k] for k in range(3)])
    if "influence_pooled" in policies:
        c = counts["influence"]
        p["influence_pooled"] = np.stack([csum[k, rows, m0 + c[k]] / (m0 + c[k]) for k in range(3)])
    out = {}
    for pol in policies:
        L = np.add.reduceat(np.log(EPS + p[pol]), off[:-1], axis=1)
        out[pol] = (L[1] - gamma * L[2]) / L[0]
    return out


def simulate(f, M_u, m0, kappa, reps, seed, policies=POLICIES, halves=False, tau=0.2):
    """{policy: [reps, N]} scores; with halves=True also returns reference scores from the
    unused half of each unit's samples."""
    rng = np.random.default_rng(seed)
    V = np.stack([sample_values(f, c, "kernel", tau) for c in CONDITIONS])
    off = f["offsets"]
    res = {k: [] for k in policies}
    ref = []
    for _ in range(reps):
        Vp = np.stack([permuted(v, rng) for v in V])
        if halves:
            h = Vp.shape[2] // 2
            L = np.add.reduceat(np.log(EPS + Vp[:, :, h:].mean(2)), off[:-1], axis=1)
            ref.append((L[1] - L[2]) / L[0])
            Vp = Vp[:, :, :h]
        for k, s in scores_one_rep(Vp, off, M_u, m0, kappa, rng, policies=policies).items():
            res[k].append(s)
    res = {k: np.array(v) for k, v in res.items()}
    return (res, np.array(ref)) if halves else res


def precision(scores, ref):
    """Mean squared error to the independent half-cache estimate, relative to the spread of
    that estimate across texts (lower is better; label-free)."""
    return {k: float(((s - ref) ** 2).mean() / ref.var(axis=1).mean()) for k, s in scores.items()}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--features", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--reps", type=int, default=20)
    ap.add_argument("--budgets", default="10,20,40")
    ap.add_argument("--manifest", default="manifests/wikimia32.json")
    ap.add_argument("--frozen", default=None,
                    help="adaptive.json whose chosen (m0, kappa) are used as-is: no tuning on this data")
    a = ap.parse_args()
    f = load(a.features, a.manifest)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    ev = subset(f, f["split"] == "eval")
    dev = subset(f, f["split"] == "dev") if a.frozen is None else None  # dev is only used for tuning

    # 1) choose (m0, kappa) per policy on dev, label-free, by split-half precision at M_u = 10 and 20
    grid = list(itertools.product([2, 3, 5], [0.0, 2.0, 8.0])) if a.frozen is None else []
    tuning = []
    for m0, kappa in grid:
        errs = {}
        for M_u in (10, 20):
            s, ref = simulate(dev, M_u, m0, kappa, a.reps, seed=1, halves=True)
            for k, v in precision(s, ref).items():
                errs.setdefault(k, []).append(v)
        tuning.append({"m0": m0, "kappa": kappa, **{k: float(np.mean(v)) for k, v in errs.items()}})
        print(f"dev m0={m0} kappa={kappa}: " + ", ".join(f"{k} {np.mean(v):.3f}" for k, v in errs.items()), flush=True)
    if a.frozen is None:
        chosen = {pol: min(tuning, key=lambda r: r[pol]) for pol in ("variability", "influence")}
        print("chosen on dev:", {k: (v["m0"], v["kappa"]) for k, v in chosen.items()})
    else:
        chosen = json.loads(Path(a.frozen).read_text())["chosen"]
        print(f"frozen from {a.frozen}:", {k: (v["m0"], v["kappa"]) for k, v in chosen.items()})

    # 2) evaluate on eval with the chosen settings; the influence setting drives random/pooled too
    results = {"tuning_dev": tuning, "chosen": {k: {"m0": v["m0"], "kappa": v["kappa"]} for k, v in chosen.items()},
               "frozen_from": a.frozen, "budgets": {}}
    for M_u in [int(b) for b in a.budgets.split(",")]:
        m0i, ki = chosen["influence"]["m0"], chosen["influence"]["kappa"]
        S = simulate(ev, M_u, m0i, ki, a.reps, seed=2, policies=("uniform", "random", "influence", "influence_pooled"))
        m0v, kv = chosen["variability"]["m0"], chosen["variability"]["kappa"]
        S["variability"] = simulate(ev, M_u, m0v, kv, a.reps, seed=2, policies=("variability",))["variability"]
        summ = summarize(S, ev["label"], ev["pair"], ref="uniform")
        prec = None
        if M_u <= 25:  # split-half precision needs the budget to fit in half the cache
            s, ref = simulate(ev, M_u, m0i, ki, a.reps, seed=3, halves=True)
            prec = precision(s, ref)
        queries = int(3 * M_u * (ev["offsets"][-1]))
        results["budgets"][M_u] = {"queries_total": queries, "summary": summ, "precision_eval": prec}
        print(f"== eval M_u={M_u} ({queries} queries)")
        for k, v in summ.items():
            print(f"  {k:<17} AUROC {100*v['auroc']:.1f} (±{100*v['auroc_sd_reps']:.1f} reps) "
                  f"Δ {100*v['delta_vs_uniform']:+.1f} [{100*v['delta_lo']:+.1f},{100*v['delta_hi']:+.1f}] "
                  f"TPR@5 {100*v['tpr5']:.1f}" + (f"  rel.MSE {prec[k]:.3f}" if prec and k in prec else ""), flush=True)

    # 3) uniform reference curve, to read off the uniform budget an adaptive policy matches
    rng = np.random.default_rng(4)
    V = np.stack([sample_values(ev, c) for c in CONDITIONS])
    curve = {}
    for M in (5, 10, 15, 20, 30, 40, 50, 70, 100):
        aucs = []
        for _ in range(a.reps if M < 100 else 1):
            Vp = np.stack([permuted(v, rng) for v in V])[:, :, :M]
            L = np.add.reduceat(np.log(EPS + Vp.mean(2)), ev["offsets"][:-1], axis=1)
            aucs.append(auroc_rows((L[1] - L[2]) / L[0], ev["label"])[0])
        curve[M] = {"auroc": float(np.mean(aucs)), "sd": float(np.std(aucs))}
    results["uniform_curve_eval"] = curve
    print("uniform curve:", {k: round(100 * v["auroc"], 1) for k, v in curve.items()})
    (out / "adaptive.json").write_text(json.dumps(results, indent=1))


if __name__ == "__main__":
    main()
