"""Post hoc: how large is the prefix contrast on MIMIR, and how robust is its exact value?

1. Two exact computations of the same token sequences: the sampler's own forward pass
   (experiments.likelihood.word_logps on the caches) and one full forward pass
   (experiments.exact_contrast, our 100-word shots, deduped model). Both are bf16. Compares per-text
   summed log-likelihoods and contrasts.
2. The relative size of the prefix effects from the MC features (M = 100): median |L_nm − L_0| / |L_0|
   and |L_nm − L_m| / |L_0|, on WikiMIA (Pythia-2.8B) and both MIMIR domains.

    python -m experiments.contrast_numerics --out results/mimir/contrast_numerics.json
"""

import argparse
import glob
import json
from pathlib import Path

import numpy as np
from scipy.stats import pearsonr, spearmanr
from transformers import AutoTokenizer

from experiments.likelihood import word_logps
from wpmia.sampler import CONDITIONS
from wpmia.scoring import aggregate, load_caches, load_features, sample_values, word_loglik

FEATURES = {"WikiMIA-32, Pythia-2.8B": "data/features/p28b_s0_m100.npz",
            "MIMIR Wikipedia": "data/features/mimir-wiki7_m100.npz",
            "MIMIR PubMed": "data/features/mimir-pmc7_m100.npz"}


def two_paths(d):
    man = json.loads(Path(f"manifests/mimir/{d}.json").read_text())
    ex = {e["id"]: e for e in man["examples"]}
    diag = {r["id"]: r for r in json.loads(Path(f"data/diag/{d}_cut_d28b.json").read_text())["rows"]}
    ids = sorted(diag)
    caches, cfg = load_caches(sorted(glob.glob(f"data/caches/d28b_s0_{d}/*")), man, ids=ids)
    tok = AutoTokenizer.from_pretrained(cfg["model"], revision=cfg["commit"])
    A = {c: np.array([np.nansum(word_logps(caches[(i, c)], tok, man["prefixes"][c], ex[i]["words"])[0]) for i in ids])
         for c in CONDITIONS}
    B = {c: np.array([diag[i][c] for i in ids]) for c in CONDITIONS}
    nA, nB = A["nonmember"] - A["member"], B["nonmember"] - B["member"]
    return {"max_abs_diff_L": {c: float(np.abs(A[c] - B[c]).max()) for c in CONDITIONS},
            "median_abs_diff_L": {c: float(np.median(np.abs(A[c] - B[c]))) for c in CONDITIONS},
            "median_abs_Lnm_minus_Lm": float(np.median(np.abs(nB))), "median_abs_L0": float(np.median(np.abs(B["none"]))),
            "pearson_numerator": float(pearsonr(nA, nB)[0]),
            "spearman_contrast": float(spearmanr(nA / A["none"], nB / B["none"])[0])}


def relative_effects():
    out = {}
    for name, path in FEATURES.items():
        f = load_features(path)
        L = {c: aggregate(word_loglik(sample_values(f, c)), f["offsets"]) for c in CONDITIONS}
        out[name] = {"median_rel_shift_nonmember_prefix": float(np.median(np.abs(L["nonmember"] - L["none"]) / np.abs(L["none"]))),
                     "median_rel_contrast_numerator": float(np.median(np.abs(L["nonmember"] - L["member"]) / np.abs(L["none"])))}
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    out = {d: two_paths(d) for d in ("mimir-wiki7", "mimir-pmc7")}
    out["mc_relative_prefix_effects"] = relative_effects()
    print(json.dumps(out, indent=1))
    Path(a.out).write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
