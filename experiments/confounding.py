"""Post hoc WikiMIA diagnostics, added after the temporal-shift finding (not prespecified).

A. Temporal confounding
   - The latest year each text mentions, by class.
   - The date-only baseline, checked in both orientations, and its agreement with WPMIA.
   - A restricted cohort of texts that mention no year after the Pile's collection (>= 2021).
     For it: class counts, AUROC with pair-bootstrap CIs, and the adaptive-allocation gain on
     its eval part (policy settings frozen from adaptive.json).
B. Prefix conditioning
   - Unprefixed log-likelihood (LL), the non-member-prefix ratio (NP_seq) and the full
     contrast (WPMIA), from Monte Carlo samples (black-box) and from exact logits (gray-box).
   - Each with and without digit-bearing scored positions. Dropping positions from the score
     does not remove dates from the context the model conditions on.

    python -m experiments.confounding --features data/features/p69b_s0_m100.npz \\
        --caches data/caches/p69b_s0/* --adaptive results/p69b_s0/adaptive/adaptive.json \\
        --out results/p69b_s0/confounding
"""

import argparse
import json
from pathlib import Path

import numpy as np
from scipy.stats import spearmanr
from transformers import AutoTokenizer

from experiments.adaptive import simulate
from experiments.common import auroc_rows, load, subset, summarize
from experiments.likelihood import word_logps
from experiments.shift import YEAR, digit_positions
from wpmia.metrics import paired_ci, tpr_at
from wpmia.sampler import CONDITIONS
from wpmia.scoring import load_caches, membership_scores, sample_values, word_loglik

CUTOFF = 2021  # the Pile was assembled in 2020: a year >= 2021 is after the training data
BINS = [("no year", None, None), ("< 2000", 0, 1999), ("2000-2016", 2000, 2016), ("2017-2020", 2017, 2020),
        ("2021", 2021, 2021), ("2022", 2022, 2022), ("2023", 2023, 2023), (">= 2024", 2024, 9999)]


def latest_years(texts):
    return [max((int(y) for y in YEAR.findall(t)), default=None) for t in texts]


def date_scores(latest):
    """Higher = member. Continuous: minus the latest year (texts without one at the median);
    rule: 1 unless the text mentions a year >= CUTOFF."""
    known = [y for y in latest if y is not None]
    med = float(np.median(known))
    cont = -np.array([med if y is None else y for y in latest], float)
    rule = np.array([0.0 if (y is not None and y >= CUTOFF) else 1.0 for y in latest])
    return cont, rule


def ci_table(scores, y, groups):
    out = paired_ci(scores, y, groups)
    for k, s in scores.items():
        out[k]["tpr5"] = tpr_at(s, y)
    return out


def kappa(a, b):
    po = np.mean(a == b)
    pe = np.mean(a) * np.mean(b) + np.mean(1 - a) * np.mean(1 - b)
    return float((po - pe) / (1 - pe))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--features", required=True)
    ap.add_argument("--caches", nargs="+", required=True)
    ap.add_argument("--adaptive", required=True)
    ap.add_argument("--manifest", default="manifests/wikimia32.json")
    ap.add_argument("--out", required=True)
    ap.add_argument("--reps", type=int, default=20)
    a = ap.parse_args()
    manifest = json.loads(Path(a.manifest).read_text())
    ex = {e["id"]: e for e in manifest["examples"]}
    f = load(a.features, a.manifest)
    y, grp, off = f["label"], f["pair"], f["offsets"]
    latest = latest_years([ex[i]["text"] for i in f["ids"]])
    date_cont, date_rule = date_scores(latest)
    res = {"note": "post hoc", "cutoff": CUTOFF}

    # per-position log-likelihoods: Monte Carlo (kernel) and exact logits
    ll_mc = {c: word_loglik(sample_values(f, c)) for c in CONDITIONS}
    caches, config = load_caches(a.caches, manifest, ids=list(f["ids"]))
    tok = AutoTokenizer.from_pretrained(config["model"], revision=config["commit"])
    ll_ex = {c: np.nan_to_num(np.concatenate([word_logps(caches[(i, c)], tok, manifest["prefixes"][c],
                                                         ex[i]["words"])[0] for i in f["ids"]]))
             for c in CONDITIONS}
    del caches
    dig = digit_positions(f, ex)
    mc_all, mc_nod = (membership_scores(ll_mc, off, weights=w) for w in (None, ~dig))
    ex_all, ex_nod = (membership_scores(ll_ex, off, weights=w) for w in (None, ~dig))

    # A1) years by class, date baseline, agreement with WPMIA
    res["latest_year_by_class"] = {
        name: {cls: int(sum(1 for yr, l in zip(latest, y) if l == lab and
                            (yr is None if lo is None else (yr is not None and lo <= yr <= hi))))
               for cls, lab in (("members", 1), ("nonmembers", 0))} for name, lo, hi in BINS}
    w = mc_all["WPMIA"]
    res["date_baseline"] = {
        "continuous": {"auroc": float(auroc_rows(date_cont, y)[0]), "auroc_reversed": float(auroc_rows(-date_cont, y)[0]),
                       "tpr5": tpr_at(date_cont, y)},
        "rule_no_year_ge_cutoff": {"auroc": float(auroc_rows(date_rule, y)[0]),
                                   "members_flagged": int(((date_rule == 0) & (y == 1)).sum()),
                                   "nonmembers_flagged": int(((date_rule == 0) & (y == 0)).sum()),
                                   "n_members": int(y.sum()), "n_nonmembers": int((1 - y).sum())}}
    dec_w = (w > np.median(w)).astype(float)
    res["agreement_with_wpmia"] = {
        "spearman_all": float(spearmanr(w, date_cont)[0]),
        "spearman_members": float(spearmanr(w[y == 1], date_cont[y == 1])[0]),
        "spearman_nonmembers": float(spearmanr(w[y == 0], date_cont[y == 0])[0]),
        "decision_agreement_wpmia_median_vs_rule": float(np.mean(dec_w == date_rule)),
        "cohen_kappa": kappa(dec_w, date_rule),
        # among non-members: does WPMIA score undated ones as more member-like than dated ones?
        "nonmembers_auroc_undated_vs_dated": float(auroc_rows(w[y == 0], date_rule[y == 0])[0])}

    # A2) cohorts without explicit post-cutoff dates
    cohorts = {"no_year_ge_cutoff": date_rule == 1, "no_year_at_all": np.array([yr is None for yr in latest])}
    res["cohorts"] = {}
    for name, keep in cohorts.items():
        S = {"WPMIA (MC)": w[keep], "LL (MC)": mc_all["LL"][keep], "NP_seq (MC)": mc_all["NP_seq"][keep],
             "WPMIA, digit positions removed (MC)": mc_nod["WPMIA"][keep],
             "Exact contrast (gray-box)": ex_all["WPMIA"][keep], "Date-only (continuous)": date_cont[keep]}
        r = {"n_members": int(y[keep].sum()), "n_nonmembers": int((1 - y[keep]).sum()),
             "n_eval_members": int(y[keep & (f["split"] == "eval")].sum()),
             "n_eval_nonmembers": int((1 - y[keep & (f["split"] == "eval")]).sum()),
             "scores": ci_table(S, y[keep], grp[keep])}
        res["cohorts"][name] = r
        print(f"cohort {name}: {r['n_members']} members, {r['n_nonmembers']} non-members | " +
              ", ".join(f"{k} {100*v['value']:.1f} [{100*v['lo']:.1f},{100*v['hi']:.1f}]" for k, v in r["scores"].items()),
              flush=True)

    # A3) adaptive gain within each cohort (eval part, frozen settings)
    chosen = json.loads(Path(a.adaptive).read_text())["chosen"]
    ci, cv = chosen["influence"], chosen["variability"]
    res["cohort_adaptive"] = {}
    for name, keep in cohorts.items():
        ev = subset(f, (f["split"] == "eval") & keep)
        res["cohort_adaptive"][name] = {"n": int(len(ev["label"])), "n_nonmembers": int((1 - ev["label"]).sum()), "budgets": {}}
        for M_u in (10, 20, 40):
            S = simulate(ev, M_u, ci["m0"], ci["kappa"], a.reps, seed=2, policies=("uniform", "random", "influence", "influence_pooled"))
            S["variability"] = simulate(ev, M_u, cv["m0"], cv["kappa"], a.reps, seed=2,
                                        policies=("variability",))["variability"]
            summ = summarize(S, ev["label"], ev["pair"], ref="uniform")
            res["cohort_adaptive"][name]["budgets"][M_u] = summ
            print(f"cohort {name} adaptive M_u={M_u}: " + ", ".join(
                f"{k} {100*v['auroc']:.1f} ({100*v['delta_vs_uniform']:+.1f} [{100*v['delta_lo']:+.1f},{100*v['delta_hi']:+.1f}])"
                for k, v in summ.items()), flush=True)

    # B) prefix conditioning with and without digit positions (all texts)
    res["prefix_conditioning"] = {}
    for src, (sa, sn) in (("mc", (mc_all, mc_nod)), ("exact", (ex_all, ex_nod))):
        for tag, sc in (("all_positions", sa), ("digit_positions_removed", sn)):
            vs_ll = ci_table({k: sc[k] for k in ("LL", "NP_seq", "WPMIA")}, y, grp)
            vs_np = paired_ci({k: sc[k] for k in ("NP_seq", "WPMIA")}, y, grp)
            res["prefix_conditioning"][f"{src}/{tag}"] = {"vs_LL": vs_ll, "WPMIA_vs_NP_seq": vs_np["WPMIA"]}
            print(f"B {src:5} {tag:24}: " + ", ".join(f"{k} {100*v['value']:.1f}" for k, v in vs_ll.items()) +
                  f" | NP-LL {100*vs_ll['NP_seq']['delta']:+.1f} [{100*vs_ll['NP_seq']['delta_lo']:+.1f},{100*vs_ll['NP_seq']['delta_hi']:+.1f}]"
                  f" | WPMIA-NP {100*vs_np['WPMIA']['delta']:+.1f} [{100*vs_np['WPMIA']['delta_lo']:+.1f},{100*vs_np['WPMIA']['delta_hi']:+.1f}]",
                  flush=True)
    print(json.dumps({k: res[k] for k in ("latest_year_by_class", "date_baseline", "agreement_with_wpmia")}, indent=1))
    Path(a.out).mkdir(parents=True, exist_ok=True)
    (Path(a.out) / "confounding.json").write_text(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
