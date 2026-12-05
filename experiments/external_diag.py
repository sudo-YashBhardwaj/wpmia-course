"""AUROCs for the post hoc exact-logit diagnostic (experiments/exact_contrast.py outputs).

For each domain and configuration (model × prefix shots): LL = L_0, NP_seq = L_nm / L_0 and
contrast = (L_nm − L_m) / L_0, with pair-bootstrap 95% CIs. Consistency check: with the deduped
model and our 100-word shots, these must match experiments.likelihood's numbers computed from the
sampler's own forward passes.

    python -m experiments.external_diag --inputs data/diag/*.json --out results/mimir/diag.json
"""

import argparse
import json
from pathlib import Path

import numpy as np

from wpmia.metrics import paired_ci, tpr_at


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--inputs", nargs="+", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    out = {}
    for path in sorted(a.inputs):
        d = json.loads(Path(path).read_text())
        rows = d["rows"]
        y = np.array([r["label"] for r in rows])
        g = np.array([r["pair"] for r in rows])
        L = {c: np.array([r[c] for r in rows]) for c in ("none", "nonmember", "member")}
        S = {"LL": L["none"], "NP_seq": L["nonmember"] / L["none"], "contrast": (L["nonmember"] - L["member"]) / L["none"]}
        res = paired_ci(S, y, g)
        for k, s in S.items():
            res[k]["tpr5"] = tpr_at(s, y)
        tokens = np.array([r["tokens_member"] for r in rows])
        key = f"{d['manifest']}|{d['prefixes']}|{d['model'].split('/')[-1]}"
        out[key] = {"n": len(rows), "max_context_tokens": int(tokens.max()), "share_over_2048": float(np.mean(tokens > 2048)),
                    "scores": res}
        print(f"{key:45} n={len(rows)} max ctx {tokens.max()} (>2048: {100*np.mean(tokens > 2048):.0f}%) | " +
              ", ".join(f"{k} {100*v['value']:.1f} [{100*v['lo']:.1f},{100*v['hi']:.1f}]" for k, v in res.items()))
    for dom in sorted({k.split("|")[0] for k in out}):
        lk = Path(f"results/{dom}/likelihood/likelihood.json")
        key = f"{dom}|cut|pythia-2.8b-deduped"
        if lk.exists() and key in out:
            e = json.loads(lk.read_text())["eval"]
            out[key]["consistency_with_sampler"] = {
                "LL": [out[key]["scores"]["LL"]["value"], e["Exact LL (scored words)"]["value"]],
                "contrast": [out[key]["scores"]["contrast"]["value"], e["Exact contrast (LL_nm-LL_m)/LL_0"]["value"]]}
            print(f"consistency {dom}: {out[key]['consistency_with_sampler']}")
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
