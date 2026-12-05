"""Gray-box likelihood diagnostic, kept separate from the black-box attack.

The sampler also stored, for each full sequence and condition, the exact token
log-probabilities from one forward pass. From them we compute:

- Loss (mean token log-likelihood), Min-K% and Min-K%++ (k = 20%) on the unprefixed text;
- exact-logit counterparts of WPMIA's prefix scores over the same scored words (every
  word after the first):
  - ReCaLL-style LL_nm / LL_0 and the contrast (LL_nm - LL_m) / LL_0, from full-softmax
    log-probabilities;
  - the same from the top-20 sampling distribution, the quantity WPMIA's sampler actually
    draws from;
- per scored word, the exact top-20 probability of the label word's tokens, compared with
  the Monte Carlo exact-match and kernel estimates. Does the estimator track the
  likelihood, or measure something else?

    python -m experiments.likelihood --features data/features/p69b_s0_m100.npz --caches data/caches/p69b_s0/* \\
        --out results/p69b_s0/likelihood
"""

import argparse
import json
from pathlib import Path

import numpy as np
from scipy.stats import spearmanr
from transformers import AutoTokenizer

from experiments.common import load
from wpmia.metrics import paired_ci, tpr_at
from wpmia.sampler import CONDITIONS
from wpmia.scoring import EPS, load_caches, membership_scores, sample_values, word_loglik


def word_logps(cache, tok, prefix, words):
    """Per scored position k >= 1: summed log p of the label word's tokens (full softmax and
    top-k), and whether the word's tokens align with the full-sequence tokenization."""
    full = prefix + "".join(words)
    enc = tok(full, return_offsets_mapping=True)
    if enc["input_ids"] != cache["base_ids"].tolist():
        raise ValueError("cached tokenization differs from the tokenizer's")
    starts = np.array([s for s, _ in enc["offset_mapping"]])
    bounds = len(prefix) + np.concatenate([[0], np.cumsum([len(w) for w in words])])
    lp = np.concatenate([[np.nan], cache["logp"]])  # lp[t] = log p(token t | tokens < t)
    lpk = np.concatenate([[np.nan], cache["logp_topk"]])
    out_full, out_topk, aligned = [], [], []
    for k in range(1, len(words)):
        sel = (starts >= bounds[k]) & (starts < bounds[k + 1])
        idx = np.flatnonzero(sel)
        ok = len(idx) > 0 and idx[0] == cache["shared_len"][k - 1] and starts[idx[0]] == bounds[k]
        out_full.append(lp[idx].sum() if len(idx) else np.nan)
        out_topk.append(lpk[idx].sum() if len(idx) else np.nan)
        aligned.append(ok)
    return np.array(out_full), np.array(out_topk), np.array(aligned)


def minkpp_scores(cache, tok, words, k=0.2):
    """Loss, Min-K% and Min-K%++ over the unprefixed text (tokens 1..L-1)."""
    lp, mu, sd = cache["logp"], cache["mu"], cache["sigma"]
    z = (lp - mu) / np.maximum(sd, 1e-6)
    n = max(1, int(round(k * len(lp))))
    return float(lp.mean()), float(np.sort(lp)[:n].mean()), float(np.sort(z)[:n].mean())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--features", required=True)
    ap.add_argument("--caches", nargs="+", required=True)
    ap.add_argument("--manifest", default="manifests/wikimia32.json")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    f = load(a.features, a.manifest)
    manifest = json.loads(Path(a.manifest).read_text())
    ex_by_id = {e["id"]: e for e in manifest["examples"]}
    caches, config = load_caches(a.caches, manifest, ids=list(f["ids"]))
    tok = AutoTokenizer.from_pretrained(config["model"], revision=config["commit"])

    wl = {c: [] for c in CONDITIONS}
    wlk = {c: [] for c in CONDITIONS}
    aligned = []
    gray = []
    for ex_id in f["ids"]:
        e = ex_by_id[ex_id]
        for c in CONDITIONS:
            full, topk, al = word_logps(caches[(ex_id, c)], tok, manifest["prefixes"][c], e["words"])
            wl[c].append(full)
            wlk[c].append(topk)
            if c == "none":
                aligned.append(al)
        gray.append(minkpp_scores(caches[(ex_id, "none")], tok, e["words"]))
    wl = {c: np.concatenate(v) for c, v in wl.items()}
    wlk = {c: np.concatenate(v) for c, v in wlk.items()}
    aligned = np.concatenate(aligned)
    gray = np.array(gray)
    print(f"{aligned.mean()*100:.2f}% of scored words align with the full-sequence tokenization")

    # per-example scores (exact log-probs replace log(eps + p-hat); same aggregation as WPMIA)
    off = f["offsets"]
    exact = membership_scores({c: np.nan_to_num(wl[c]) for c in CONDITIONS}, off)
    exact_topk = membership_scores({c: np.maximum(np.nan_to_num(wlk[c], nan=0.0), np.log(EPS))
                                    for c in CONDITIONS}, off)
    ll_mc = {c: word_loglik(sample_values(f, c, "kernel")) for c in CONDITIONS}
    ll_exact_mc = {c: word_loglik(sample_values(f, c, "exact")) for c in CONDITIONS}
    wpmia = membership_scores(ll_mc, off)

    results = {}
    for split in ("all", "eval"):
        mask = np.ones(len(f["label"]), bool) if split == "all" else f["split"] == "eval"
        lab, grp = f["label"][mask], f["pair"][mask]
        S = {"WPMIA (black-box, kernel, M=100)": wpmia["WPMIA"][mask],
             "Loss (gray-box)": gray[mask, 0], "Min-K% 20%": gray[mask, 1], "Min-K%++ 20%": gray[mask, 2],
             "Exact LL_nm/LL_0": exact["NP_seq"][mask], "Exact contrast (LL_nm-LL_m)/LL_0": exact["WPMIA"][mask],
             "Exact top-20 contrast": exact_topk["WPMIA"][mask], "Exact LL (scored words)": exact["LL"][mask]}
        ci = paired_ci(S, lab, grp)
        results[split] = {k: {**v, "tpr5": tpr_at(S[k], lab)} for k, v in ci.items()}
        results[split]["spearman_wpmia_vs_exact_contrast"] = float(spearmanr(S["WPMIA (black-box, kernel, M=100)"],
                                                                            S["Exact contrast (LL_nm-LL_m)/LL_0"])[0])
        print(f"== {split}")
        for k, v in ci.items():
            print(f"  {k:<34} AUROC {100*v['value']:.1f} [{100*v['lo']:.1f},{100*v['hi']:.1f}] TPR@5 "
                  f"{100*results[split][k]['tpr5']:.1f}")

    # does the MC estimator track the exact word probability?
    sel = aligned & np.isfinite(wlk["none"])
    pos = {}
    for c in CONDITIONS:
        pos[c] = {
            "spearman_exactmatch_mc_vs_topk_prob": float(spearmanr(ll_exact_mc[c][sel], wlk[c][sel])[0]),
            "spearman_kernel_mc_vs_topk_prob": float(spearmanr(ll_mc[c][sel], wlk[c][sel])[0]),
            "spearman_kernel_mc_vs_full_prob": float(spearmanr(ll_mc[c][sel], wl[c][sel])[0]),
            "mean_mc_exact_match_p": float(np.exp(ll_exact_mc[c][sel]).mean()),
            "mean_topk_word_p": float(np.exp(wlk[c][sel]).mean()),
        }
    results["position_level"] = pos
    results["aligned_fraction"] = float(aligned.mean())
    print(json.dumps(pos, indent=1))
    Path(a.out).mkdir(parents=True, exist_ok=True)
    (Path(a.out) / "likelihood.json").write_text(json.dumps(results, indent=1))


if __name__ == "__main__":
    main()
