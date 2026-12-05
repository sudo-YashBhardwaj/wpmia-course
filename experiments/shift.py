"""WikiMIA's temporal shift: how much of WPMIA's signal comes from dates, and whether the
query-efficiency conclusions survive without them.

WikiMIA non-members describe events after the model's training cutoff, so many mention
2022 or 2023. This script measures:
- a blind baseline that uses no model: minus the latest year the text mentions;
- WPMIA on all positions, without digit-bearing positions, and on those positions alone;
- the per-position contrast AUROC in the first decile, with and without digits;
- Experiments A and B rerun unchanged on eval with digit positions removed, using the
  policy settings in the campaign's adaptive.json (chosen on dev; not re-tuned);
- the share of influence-allocated samples that lands on digit positions.

    python -m experiments.shift --features data/features/p69b_s0_m100.npz \\
        --adaptive results/p69b_s0/adaptive/adaptive.json --out results/p69b_s0/shift
"""

import argparse
import json
import re
from pathlib import Path

import numpy as np

from experiments.adaptive import simulate
from experiments.common import auroc_rows, load, permuted, subset, summarize
from experiments.coverage import evidence_by_position, scores as coverage_scores
from wpmia.allocation import allocate, policy_weights
from wpmia.metrics import tpr_at
from wpmia.sampler import CONDITIONS
from wpmia.scoring import EPS, sample_values

YEAR = re.compile(r"\b(1[5-9]\d\d|20[0-3]\d)\b")


def digit_positions(f, examples):
    """Boolean per scored position: the label word contains a digit (first word never scored)."""
    words = [w for i in f["ids"] for w in examples[i]["words"][1:]]
    if len(words) != f["offsets"][-1]:
        raise ValueError(f"{len(words)} scored words vs {f['offsets'][-1]} positions")
    return np.array([any(ch.isdigit() for ch in w) for w in words])


def keep_positions(f, keep):
    """Features restricted to the positions in `keep`, offsets recomputed."""
    ex = np.repeat(np.arange(len(f["offsets"]) - 1), np.diff(f["offsets"]))
    n = np.bincount(ex[keep], minlength=len(f["offsets"]) - 1)
    if (n == 0).any():
        raise ValueError("a text would have no positions left")
    g = {k: (v[keep] if k.split(".")[0] in ("eq", "cos", "text_id") else v) for k, v in f.items()}
    g["offsets"] = np.concatenate([[0], np.cumsum(n)])
    return g


def wpmia(f, mask, tau=0.2):
    ex = np.repeat(np.arange(len(f["offsets"]) - 1), np.diff(f["offsets"]))
    L = {c: np.bincount(ex[mask], weights=np.log(EPS + sample_values(f, c, "kernel", tau).mean(1))[mask],
                        minlength=len(f["offsets"]) - 1) for c in CONDITIONS}
    return (L["nonmember"] - L["member"]) / L["none"]


def influence_share(f, dig, M_u, m0, kappa, rng):
    """Fraction of post-pilot samples the influence policy puts on digit positions (one order)."""
    V = np.stack([permuted(sample_values(f, c), rng) for c in CONDITIONS])
    off, on, total = f["offsets"], 0, 0
    for e in range(len(off) - 1):
        a, b = off[e], off[e + 1]
        budget = 3 * (b - a) * (M_u - m0)
        c = allocate(policy_weights(V[:, a:b, :m0], "influence", kappa).ravel(), budget, 1,
                     V.shape[2] - m0).reshape(3, b - a)
        on += c[:, dig[a:b]].sum()
        total += budget
    return float(on / total)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--features", required=True)
    ap.add_argument("--adaptive", required=True)
    ap.add_argument("--manifest", default="manifests/wikimia32.json")
    ap.add_argument("--out", required=True)
    ap.add_argument("--reps", type=int, default=20)
    a = ap.parse_args()
    examples = {e["id"]: e for e in json.loads(Path(a.manifest).read_text())["examples"]}
    f = load(a.features, a.manifest)
    y, dig = f["label"], digit_positions(f, examples)
    res = {}

    # 1) all 760: blind baseline, WPMIA with and without digit positions
    years = [[int(x) for x in YEAR.findall(examples[i]["text"])] for i in f["ids"]]
    blind = -np.array([max(ys) if ys else 2000 for ys in years], float)
    recent = np.array([bool(ys) and max(ys) >= 2022 for ys in years])
    ex = np.repeat(np.arange(len(y)), np.diff(f["offsets"]))
    any_dig = np.bincount(ex, weights=dig, minlength=len(y)) > 0
    rel = np.concatenate([(np.arange(n) + 0.5) / n for n in np.diff(f["offsets"])])
    contrast = (np.log(EPS + sample_values(f, "member").mean(1)) - np.log(EPS + sample_values(f, "nonmember").mean(1)))
    first = {}
    for name, m in (("first_decile_all", rel < 0.1), ("first_decile_no_digits", (rel < 0.1) & ~dig),
                    ("rest_no_digits", (rel >= 0.1) & ~dig)):
        s, c = np.bincount(ex[m], contrast[m], len(y)), np.bincount(ex[m], minlength=len(y))
        first[name] = float(auroc_rows(s[c > 0] / c[c > 0], y[c > 0])[0])
    s_all, s_nod = wpmia(f, np.ones_like(dig)), wpmia(f, ~dig)
    with np.errstate(invalid="ignore"):  # texts without a digit position are 0/0; excluded via any_dig
        s_dig = wpmia(f, dig)
    res["all"] = {
        "n": int(len(y)), "digit_position_share": float(dig.mean()),
        "nonmembers_with_year_ge_2022": float(recent[y == 0].mean()), "members_with_year_ge_2022": float(recent[y == 1].mean()),
        "blind_latest_year": {"auroc": float(auroc_rows(blind, y)[0]), "tpr5": tpr_at(blind, y)},
        "wpmia_all_positions": float(auroc_rows(s_all, y)[0]),
        "wpmia_without_digit_positions": {"auroc": float(auroc_rows(s_nod, y)[0]), "tpr5": tpr_at(s_nod, y)},
        "wpmia_digit_positions_only": {"auroc": float(auroc_rows(s_dig[any_dig], y[any_dig])[0]), "n": int(any_dig.sum())},
        "contrast_auroc_by_region": first}
    r = res["all"]
    print(f"blind latest-year AUROC {100*r['blind_latest_year']['auroc']:.1f} | WPMIA all {100*r['wpmia_all_positions']:.1f}, "
          f"no digits {100*r['wpmia_without_digit_positions']['auroc']:.1f}, digits only "
          f"{100*r['wpmia_digit_positions_only']['auroc']:.1f} | {first}", flush=True)

    # 2) eval, digit positions removed: Experiments A and B unchanged
    ev = subset(f, f["split"] == "eval")
    ev_dig = digit_positions(ev, examples)
    nod = keep_positions(ev, ~ev_dig)
    chosen = json.loads(Path(a.adaptive).read_text())["chosen"]
    res["eval_no_digits"] = {"n": int(len(ev["label"])), "coverage": {}, "adaptive": {},
                             "evidence_by_position": evidence_by_position(nod)}
    for b in (5, 10, 20):
        S = {f"{d}_{fr:g}": coverage_scores(nod, b, d, fr, a.reps, seed=10 + b)
             for d, fr in (("all", 1.0), ("stratified", 0.5), ("suffix", 0.5), ("prefix", 0.5))}
        res["eval_no_digits"]["coverage"][b] = summ = summarize(S, nod["label"], nod["pair"], ref="all_1")
        print(f"A b={b}: " + ", ".join(f"{k} {100*v['auroc']:.1f} ({100*v['delta_vs_all_1']:+.1f} "
                                      f"[{100*v['delta_lo']:+.1f},{100*v['delta_hi']:+.1f}])" for k, v in summ.items()), flush=True)
    ci, cv = chosen["influence"], chosen["variability"]
    for M_u in (10, 20, 40):
        S = simulate(nod, M_u, ci["m0"], ci["kappa"], a.reps, seed=2,
                     policies=("uniform", "random", "influence", "influence_pooled"))
        S["variability"] = simulate(nod, M_u, cv["m0"], cv["kappa"], a.reps, seed=2, policies=("variability",))["variability"]
        res["eval_no_digits"]["adaptive"][M_u] = summ = summarize(S, nod["label"], nod["pair"], ref="uniform")
        print(f"B M_u={M_u}: " + ", ".join(f"{k} {100*v['auroc']:.1f} ({100*v['delta_vs_uniform']:+.1f} "
                                          f"[{100*v['delta_lo']:+.1f},{100*v['delta_hi']:+.1f}])" for k, v in summ.items()), flush=True)

    # 3) where the influence policy spends its samples (all eval positions)
    rng = np.random.default_rng(6)
    res["influence_share_on_digit_positions"] = {
        "uniform": float(ev_dig.mean()),
        **{f"influence_M_u={M_u}": influence_share(ev, ev_dig, M_u, ci["m0"], ci["kappa"], rng) for M_u in (10, 20, 40)}}
    print("sample share on digit positions:", {k: round(v, 3) for k, v in res["influence_share_on_digit_positions"].items()})
    Path(a.out).mkdir(parents=True, exist_ok=True)
    (Path(a.out) / "shift.json").write_text(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
