"""Independent sampling seed vs. resampling one cache (Table 13 analogue), and a clean
precision check for the allocation policies.

Given features of the same examples from two independent sampling runs (seed A, seed B):
- AUROC at each M for both seeds (first M samples), and the within-cache sd from random
  M-subsets. The latter understates seed-to-seed variation once M nears the cache size;
- reliability: Spearman correlation of per-text WPMIA scores between the seeds;
- precision of each Experiment-B policy run on seed A, against seed B at M=100 as a fully
  independent reference (MSE relative to the spread of the reference). The policies'
  settings come from seed A's adaptive.json (chosen on dev).

    python -m experiments.seeds --a data/features/p69b_s0_m100.npz --b data/features/p69b_s1_m100.npz \\
        --adaptive results/p69b_s0/adaptive/adaptive.json --out results/seeds
"""

import argparse
import json
from pathlib import Path

import numpy as np
from scipy.stats import spearmanr

from experiments.adaptive import simulate
from experiments.common import auroc_rows, load, permuted, subset
from wpmia.sampler import CONDITIONS
from wpmia.scoring import EPS, sample_values

BUDGETS = [5, 10, 20, 40, 70, 100]


def wpmia_first(f, m, start=0):
    L = np.stack([np.add.reduceat(np.log(EPS + sample_values(f, c)[:, start:start + m].mean(1)), f["offsets"][:-1])
                  for c in CONDITIONS])
    return (L[1] - L[2]) / L[0]


def block_aurocs(f, m, y):
    """AUROC of each disjoint block of m samples, in generation order. Rounds have their own
    seeds, so the blocks are independent draws: unlike random subsets of one cache, their spread
    is a true sampling sd at budget m."""
    return [float(auroc_rows(wpmia_first(f, m, start), y)[0]) for start in range(0, f["m"] - m + 1, m)]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--a", required=True)
    ap.add_argument("--b", required=True)
    ap.add_argument("--adaptive", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--reps", type=int, default=20)
    a = ap.parse_args()
    fa, fb = load(a.a), load(a.b)
    common = sorted(set(fa["ids"]) & set(fb["ids"]))
    fa = subset(fa, np.isin(fa["ids"], common))
    fb = subset(fb, np.isin(fb["ids"], common))
    assert list(fa["ids"]) == list(fb["ids"]) and (fa["offsets"] == fb["offsets"]).all()
    y = fa["label"]
    res = {"n": len(common), "by_M": {}}
    rng = np.random.default_rng(0)
    for m in [b for b in BUDGETS if b <= min(fa["m"], fb["m"])]:
        sa, sb = wpmia_first(fa, m), wpmia_first(fb, m)
        within = []
        for _ in range(a.reps):
            V = np.stack([permuted(sample_values(fa, c), rng)[:, :m] for c in CONDITIONS])
            L = np.add.reduceat(np.log(EPS + V.mean(2)), fa["offsets"][:-1], axis=1)
            within.append(auroc_rows((L[1] - L[2]) / L[0], y)[0])
        blocks = block_aurocs(fa, m, y) + block_aurocs(fb, m, y)
        res["by_M"][m] = {"auroc_seed_a": float(auroc_rows(sa, y)[0]), "auroc_seed_b": float(auroc_rows(sb, y)[0]),
                          "within_cache_sd": float(np.std(within)),
                          "disjoint_blocks": len(blocks), "disjoint_block_mean": float(np.mean(blocks)),
                          "disjoint_block_sd": float(np.std(blocks, ddof=1)) if len(blocks) > 1 else None,
                          "spearman_scores_a_vs_b": float(spearmanr(sa, sb)[0])}
        r = res["by_M"][m]
        print(f"M={m:>3}: seed A {100*r['auroc_seed_a']:.1f}  seed B {100*r['auroc_seed_b']:.1f}  "
              f"within-cache sd {100*r['within_cache_sd']:.1f}  disjoint blocks {r['disjoint_blocks']}: "
              f"{100*r['disjoint_block_mean']:.1f} ± {100*(r['disjoint_block_sd'] or 0):.1f}  "
              f"score Spearman {r['spearman_scores_a_vs_b']:.3f}")

    if Path(a.adaptive).exists():
        ad = json.loads(Path(a.adaptive).read_text())
        ea, eb = (subset(f, f["split"] == "eval") for f in (fa, fb))  # as in Experiment B
        ref = wpmia_first(eb, eb["m"])
        res["policy_precision_split"] = "eval"
        res["policy_precision_vs_independent_seed"] = {}
        for M_u in (10, 20, 40):
            ci, cv = ad["chosen"]["influence"], ad["chosen"]["variability"]
            S = simulate(ea, M_u, ci["m0"], ci["kappa"], a.reps, seed=5,
                         policies=("uniform", "random", "influence", "influence_pooled"))
            S["variability"] = simulate(ea, M_u, cv["m0"], cv["kappa"], a.reps, seed=5,
                                        policies=("variability",))["variability"]
            rel = {k: float(((s - ref) ** 2).mean() / ref.var()) for k, s in S.items()}
            res["policy_precision_vs_independent_seed"][M_u] = rel
            print(f"M_u={M_u}: relative MSE vs seed B (M=100): " + ", ".join(f"{k} {v:.3f}" for k, v in rel.items()))
    Path(a.out).mkdir(parents=True, exist_ok=True)
    (Path(a.out) / "seeds.json").write_text(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
