"""Checks on the Experiment-B gains: CI robustness, replicate consistency, and wall-clock cost.

1. The influence − uniform AUROC difference is recomputed from the same simulated scores
   (adaptive.py's seed). It gets an independent bootstrap seed and 2,000 resamples, and the
   share of the 20 sample orders in which influence beats uniform.
2. Cost model. Our sampler's measured GPU time per (text, condition) is linear in the number
   of samples drawn in one call: t = a + b * samples. The fixed part a is mostly the forward
   pass over the full context. a and b are fitted to the per-stage timings in costs.json.
   A two-stage policy makes two calls (pilot, then the rest), so it pays a twice. Uniform
   sampling at the budget matching the policy's AUROC pays it once. This is a cost model
   built from measured timings, not a live adaptive run.

    python -m experiments.adaptive_check --campaigns p69b_s0 p69b_s1 p28b_s0 --out results/adaptive_check.json
"""

import argparse
import json
from pathlib import Path

import numpy as np

from experiments.adaptive import simulate
from experiments.common import auroc_rows, load, subset
from wpmia.metrics import bootstrap_index


def matched_budget(curve, auroc):
    M = np.array(sorted(int(k) for k in curve))
    A = np.maximum.accumulate([curve[str(m)]["auroc"] for m in M])
    return float(np.interp(auroc, A, M)) if auroc <= A[-1] else float("nan")


def cost_model(costs):
    """Least-squares a, b in t = a + b * samples over the stages (samples drawn per stage)."""
    stages = sorted((int(m), v["mean_s"]) for m, v in costs["seconds_per_text_condition_by_stage"].items())
    drawn = np.diff([0] + [m for m, _ in stages])
    t = np.array([s for _, s in stages])
    b, a = np.polyfit(drawn, t, 1)
    return float(a), float(b), float(np.max(np.abs(a + b * drawn - t)))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--campaigns", nargs="+", required=True)
    ap.add_argument("--manifest", default="manifests/wikimia32.json")
    ap.add_argument("--results", default="results")
    ap.add_argument("--out", required=True)
    ap.add_argument("--reps", type=int, default=20)
    a = ap.parse_args()
    out = {}
    for c in a.campaigns:
        ad = json.loads((Path(a.results) / c / "adaptive/adaptive.json").read_text())
        f = load(f"data/features/{c}_m100.npz", a.manifest)
        ev = subset(f, f["split"] == "eval")
        ci = ad["chosen"]["influence"]
        a_s, b_s, resid = cost_model(json.loads((Path(a.results) / c / "costs.json").read_text()))
        res = {"cost_model": {"a_seconds": a_s, "b_seconds_per_sample": b_s, "max_abs_residual": resid}, "budgets": {}}
        for M_u in (10, 20, 40):
            S = simulate(ev, M_u, ci["m0"], ci["kappa"], a.reps, seed=2, policies=("uniform", "influence"))
            y = ev["label"]
            d_rep = auroc_rows(S["influence"], y) - auroc_rows(S["uniform"], y)
            boots = np.array([auroc_rows(S["influence"][:, i], y[i]).mean() - auroc_rows(S["uniform"][:, i], y[i]).mean()
                              for i in bootstrap_index(ev["pair"], 2000, seed=12345)])
            stored = ad["budgets"][str(M_u)]["summary"]["influence"]
            m_eq = matched_budget(ad["uniform_curve_eval"], stored["auroc"])
            t_adaptive = 2 * a_s + b_s * M_u            # pilot call + second call, M_u samples in all
            t_uniform_matched = a_s + b_s * m_eq        # one call at the matched uniform budget
            res["budgets"][M_u] = {
                "delta": float(d_rep.mean()), "ci_independent_bootstrap": [float(np.percentile(boots, 2.5)), float(np.percentile(boots, 97.5))],
                "ci_stored": [stored["delta_lo"], stored["delta_hi"]], "delta_stored": stored["delta_vs_uniform"],
                "share_of_orders_influence_better": float(np.mean(d_rep > 0)),
                "matched_uniform_budget": m_eq, "query_saving": float(1 - M_u / m_eq) if m_eq == m_eq else None,
                "seconds_adaptive": t_adaptive, "seconds_uniform_matched": t_uniform_matched,
                "wallclock_saving": float(1 - t_adaptive / t_uniform_matched) if m_eq == m_eq else None}
            r = res["budgets"][M_u]
            print(f"{c} M_u={M_u}: Δ {100*r['delta']:+.2f} CI {np.round(100*np.array(r['ci_independent_bootstrap']),2)} "
                  f"(stored {np.round(100*np.array(r['ci_stored']),2)}), better in {100*r['share_of_orders_influence_better']:.0f}% of orders | "
                  f"matched uniform M {m_eq:.1f}: query saving {100*(r['query_saving'] or 0):.0f}%, "
                  f"wall-clock {r['seconds_adaptive']:.3f}s vs {r['seconds_uniform_matched']:.3f}s ({100*(r['wallclock_saving'] or 0):+.0f}%)", flush=True)
        print(f"{c} cost model: a = {a_s:.3f} s per call, b = {1000*b_s:.2f} ms per sample (max residual {resid:.3f} s)")
        out[c] = res
    Path(a.out).write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
