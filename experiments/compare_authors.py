"""Check our per-text WPMIA log-likelihoods against the authors' released ones.

`upstream/scripts_output_rebuttal/mechanism/..._per_target.csv` holds, for every length-32 target,
L0, Lnm and Lm (summed log(eps + p-hat), tau=0.2, M=100) from the authors' own cache.
Ours come from an independent sampling run, so they should agree up to Monte Carlo
noise: high correlation, small mean difference.

    python -m experiments.compare_authors --features data/features/p69b_s0_m100.npz \\
        --out results/p69b_s0/compare_authors.json
"""

import argparse
import csv
import json
from pathlib import Path

import numpy as np
from scipy.stats import pearsonr, spearmanr

from wpmia.sampler import CONDITIONS
from wpmia.scoring import aggregate, load_features, sample_values, word_loglik

MECH = Path("upstream/scripts_output_rebuttal/mechanism/wikimia_pythia69b_prefix_mechanism_per_target.csv")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--features", required=True)
    ap.add_argument("--manifest", default="manifests/wikimia32.json")
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    f = load_features(a.features)
    tid = {e["id"]: e["target_id"] for e in json.loads(Path(a.manifest).read_text())["examples"]}
    theirs = {r["target_id"]: r for r in csv.DictReader(MECH.open())}
    ours = {c: aggregate(word_loglik(sample_values(f, c, "kernel", 0.2)), f["offsets"]) for c in CONDITIONS}
    keys = {"none": "L0", "nonmember": "Lnm", "member": "Lm"}
    res = {"n": len(f["ids"])}
    for c in CONDITIONS:
        t = np.array([float(theirs[tid[i]][keys[c]]) for i in f["ids"]])
        o = ours[c]
        res[keys[c]] = {"pearson": float(pearsonr(o, t)[0]), "spearman": float(spearmanr(o, t)[0]),
                        "mean_ours": float(o.mean()), "mean_theirs": float(t.mean()),
                        "mean_abs_diff": float(np.abs(o - t).mean())}
    s_o = (ours["nonmember"] - ours["member"]) / ours["none"]
    t = {k: np.array([float(theirs[tid[i]][k]) for i in f["ids"]]) for k in ("L0", "Lnm", "Lm")}
    s_t = (t["Lnm"] - t["Lm"]) / t["L0"]
    res["WPMIA_score"] = {"pearson": float(pearsonr(s_o, s_t)[0]), "spearman": float(spearmanr(s_o, s_t)[0])}
    print(json.dumps(res, indent=1))
    if a.out:
        Path(a.out).parent.mkdir(parents=True, exist_ok=True)
        Path(a.out).write_text(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
