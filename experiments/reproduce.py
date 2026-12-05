"""P0 reproduction: Fig. 3(b) sampling-budget curve, Table 3 components, Table 4 estimators.

No hyperparameter is tuned here: we use the paper's values (tau=0.2, gamma=1, eps=1e-8).
We report both the paper protocol (all 760 targets) and our held-out eval split (690).

    python -m experiments.reproduce --features data/features/p69b_s0_m100.npz --out results/p69b_s0/p0
"""

import argparse
import json
from pathlib import Path

import numpy as np

from wpmia.metrics import auroc, paired_ci, tpr_at
from wpmia.sampler import CONDITIONS
from wpmia.scoring import (load_features, membership_scores, sample_values, simmia_label_freq,
                           truncated_word_loglik, word_loglik)

# Published values, WikiMIA length 32, Pythia-6.9B (paper tables; Fig. 3b has no table).
PUBLISHED = {
    "table3": {"LL": 58.8, "NP_seq": 75.5, "NP_word": 52.0, "MP_word": 51.4, "WPMIA": 84.8},
    "table4": {("exact", "none"): 59.87, ("exact", "NP"): 73.88, ("exact", "MP"): 81.00,
               ("cosine", "none"): 57.93, ("cosine", "NP"): 70.57, ("cosine", "MP"): 79.80,
               ("kernel", "none"): 58.75, ("kernel", "NP"): 75.47, ("kernel", "MP"): 84.78},
    # Table 13: mean +- sd over five sampling seeds, produced with frequency-sorted truncation
    "table13": {10: (68.32, 1.10), 20: (71.84, 0.96), 30: (75.11, 0.83), 40: (78.32, 0.49), 50: (80.90, 0.64),
                60: (82.31, 0.83), 70: (83.17, 0.49), 80: (83.58, 0.55), 90: (84.13, 0.41), 100: (84.48, 0.29)},
}
BUDGETS = [5, 10, 20, 40, 70, 100]


def ll_all(feats, estimator="kernel", tau=0.2, m=None, cols=None):
    out = {}
    for c in CONDITIONS:
        v = sample_values(feats, c, estimator, tau)
        v = v[:, cols] if cols is not None else (v[:, :m] if m else v)
        out[c] = word_loglik(v)
    return out


def subset(feats, mask):
    """Restrict feature arrays to examples in `mask`."""
    off = feats["offsets"]
    rows = np.concatenate([np.arange(off[i], off[i + 1]) for i in np.flatnonzero(mask)])
    sub = {k: v[rows] for k, v in feats.items() if k.split(".")[0] in ("eq", "cos", "text_id")}
    n = np.diff(off)[mask]
    sub.update(offsets=np.concatenate([[0], np.cumsum(n)]), label=feats["label"][mask],
               split=feats["split"][mask], pair=feats["pair"][mask], m=feats["m"],
               word_of_text=feats["word_of_text"], words=feats["words"], label_word=feats["label_word"][rows])
    return sub


def budget_curve(f, n_rep, seed=0):
    """AUROC of WPMIA vs. M: first-M samples, random M-subsets (repeats of one cache), and the
    author code's frequency-sorted truncation."""
    rng = np.random.default_rng(seed)
    rows = []
    for m in [b for b in BUDGETS if b <= f["m"]]:
        s = membership_scores(ll_all(f, m=m), f["offsets"])["WPMIA"]
        reps = []
        for _ in range(n_rep):
            cols = rng.permutation(f["m"])[:m]
            reps.append(auroc(membership_scores(ll_all(f, cols=cols), f["offsets"])["WPMIA"], f["label"]))
        ll_t = {c: truncated_word_loglik(f[f"text_id.{c}"], sample_values(f, c), m) for c in CONDITIONS}
        trunc = membership_scores(ll_t, f["offsets"])["WPMIA"]
        rows.append({"M": m, "first_M_auroc": auroc(s, f["label"]), "first_M_tpr5": tpr_at(s, f["label"]),
                     "random_subset_auroc_mean": float(np.mean(reps)), "random_subset_auroc_sd": float(np.std(reps)),
                     "truncated_auroc": auroc(trunc, f["label"]), "truncated_tpr5": tpr_at(trunc, f["label"])})
    return rows


def tables(f):
    t3 = {}
    for how in ("sum", "mean"):
        s = membership_scores(ll_all(f), f["offsets"], how=how)
        t3[how] = s
    t4 = {}
    for est in ("exact", "cosine", "kernel"):
        s = membership_scores(ll_all(f, est), f["offsets"])
        t4[(est, "none")], t4[(est, "NP")], t4[(est, "MP")] = s["LL"], s["NP_seq"], s["WPMIA"]
    return t3, t4


def sensitivity(f):
    """Fig. 4 (tau) and Fig. 5 (gamma): sensitivity only, nothing is selected from these."""
    taus = {t: auroc(membership_scores(ll_all(f, tau=t), f["offsets"])["WPMIA"], f["label"])
            for t in (0.03, 0.05, 0.1, 0.15, 0.2, 0.3, 0.5)}
    ll = ll_all(f)
    gammas = {g: auroc(membership_scores(ll, f["offsets"], gamma=g)["WPMIA"], f["label"])
              for g in (0.0, 0.25, 0.5, 0.75, 1.0)}
    return {"tau": taus, "gamma": gammas}


def simmia_baselines(f):
    """SimMIA (relative_semantic_ratio) and an exact-match SimMIA* (relative_label_ratio without
    its prefix-match fallback): -mean_i ratio of non-member-prefix to unprefixed word mass."""
    out = {}
    n = np.diff(f["offsets"])
    orig = sample_values(f, "none", "cosine").mean(1)
    prep = sample_values(f, "nonmember", "cosine").mean(1)
    score = -np.add.reduceat(np.nan_to_num(prep / (orig + 1e-11)), f["offsets"][:-1]) / n
    out["SimMIA"] = {"auroc": auroc(score, f["label"]), "tpr5": tpr_at(score, f["label"])}
    orig = simmia_label_freq(f["text_id.none"], f["word_of_text"], f["label_word"], f["words"])
    prep = simmia_label_freq(f["text_id.nonmember"], f["word_of_text"], f["label_word"], f["words"])
    score = -np.add.reduceat(np.nan_to_num(prep / orig), f["offsets"][:-1]) / n
    out["SimMIA*"] = {"auroc": auroc(score, f["label"]), "tpr5": tpr_at(score, f["label"])}
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--features", required=True)
    ap.add_argument("--manifest", default="manifests/wikimia32.json")
    ap.add_argument("--out", required=True)
    ap.add_argument("--reps", type=int, default=20)
    a = ap.parse_args()
    feats = load_features(a.features)
    manifest = json.loads(Path(a.manifest).read_text())
    pair = {e["id"]: e["pair"] for e in manifest["examples"]}
    feats["pair"] = np.array([pair[i] for i in feats["ids"]])
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)

    report = {"m": feats["m"], "config": str(feats.get("config")), "published": {
        "table3": PUBLISHED["table3"], "table4": {f"{k[0]}|{k[1]}": v for k, v in PUBLISHED["table4"].items()},
        "table13": PUBLISHED["table13"]}}
    for name, mask in (("all", np.ones(len(feats["label"]), bool)), ("eval", feats["split"] == "eval")):
        f = subset(feats, mask)
        lab, grp = f["label"], f["pair"]
        t3, t4 = tables(f)
        res = {"n": int(mask.sum())}
        res["table3"] = {how: paired_ci({k: t3[how][k] for k in ("LL", "NP_seq", "NP_word", "MP_word", "WPMIA")},
                                        lab, grp) for how in ("sum", "mean")}
        res["table3_tpr5"] = {how: {k: tpr_at(v, lab) for k, v in t3[how].items()} for how in ("sum", "mean")}
        res["table4"] = {f"{k[0]}|{k[1]}": v for k, v in paired_ci({k: v for k, v in t4.items()}, lab, grp).items()}
        res["table4_tpr5"] = {f"{k[0]}|{k[1]}": tpr_at(v, lab) for k, v in t4.items()}
        res["budget_curve"] = budget_curve(f, a.reps)
        res["sensitivity"] = sensitivity(f)
        res["baselines"] = simmia_baselines(f)
        res["scores"] = {"WPMIA": t3["sum"]["WPMIA"].tolist(), "label": lab.tolist()}  # for Fig. 2
        report[name] = res
        print(f"== {name} (n={res['n']}, M={feats['m']})")
        for how in ("sum", "mean"):
            print(f"  Table 3 [{how}]: " + ", ".join(f"{k} {100*v['value']:.1f}" for k, v in res["table3"][how].items()))
        print("  Table 4: " + ", ".join(f"{k} {100*v['value']:.1f}" for k, v in res["table4"].items()))
        print("  tau:", {k: round(100 * v, 1) for k, v in res["sensitivity"]["tau"].items()},
              " gamma:", {k: round(100 * v, 1) for k, v in res["sensitivity"]["gamma"].items()})
        print("  baselines:", {k: round(100 * v["auroc"], 1) for k, v in res["baselines"].items()})
        for r in res["budget_curve"]:
            print(f"  M={r['M']:>3}: first-M {100*r['first_M_auroc']:.1f}  random {100*r['random_subset_auroc_mean']:.1f}"
                  f"±{100*r['random_subset_auroc_sd']:.1f}  truncated {100*r['truncated_auroc']:.1f}")
    (out / "p0.json").write_text(json.dumps(report, indent=1, default=str))
    print(f"wrote {out/'p0.json'}")


if __name__ == "__main__":
    main()
