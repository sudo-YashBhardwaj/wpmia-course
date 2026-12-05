"""MIMIR external validation: collect the per-domain results into results/mimir/external.json.

For each domain it reads results/<name>/{adaptive,likelihood}/…json and costs.json, which come
from the unchanged scripts run with the domain's manifest and the frozen WikiMIA policy. From the
manifest texts it computes the date-only negative control, as in experiments.confounding.

    python -m experiments.external --domains mimir-wiki7 mimir-pmc7 --out results/mimir/external.json
"""

import argparse
import json
from pathlib import Path

import numpy as np

from experiments.common import load
from experiments.confounding import CUTOFF, date_scores, latest_years
from wpmia.metrics import paired_ci, tpr_at

# Published Table 16 (Pythia-2.8B column; the paper says Pythia-dedup), ngram_7_0.2, full 10-shot prefixes
TABLE16 = {"mimir-wiki7": {"WPMIA": 65.7, "SimMIA": 65.1, "Loss": 66.2, "Min-K%": 65.6, "Min-K%++": 64.2},
           "mimir-pmc7": {"WPMIA": 77.9, "SimMIA": 75.1, "Loss": 77.8, "Min-K%": 77.8, "Min-K%++": 66.0}}
GRAY = {"Loss": "Loss (gray-box)", "Min-K%": "Min-K% 20%", "Min-K%++": "Min-K%++ 20%",
        "Exact contrast": "Exact contrast (LL_nm-LL_m)/LL_0", "Exact top-20 contrast": "Exact top-20 contrast",
        "Exact NP_seq": "Exact LL_nm/LL_0", "Exact LL": "Exact LL (scored words)"}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--domains", nargs="+", required=True)
    ap.add_argument("--results", default="results")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    out = {}
    for d in a.domains:
        R = Path(a.results) / d
        man_path = f"manifests/mimir/{d}-eval.json"  # the filter check's combined evaluation manifest
        if not Path(man_path).exists():
            man_path = f"manifests/mimir/{d}.json"
        manifest = json.loads(Path(man_path).read_text())
        ad = json.loads((R / "adaptive/adaptive.json").read_text())
        lk = json.loads((R / "likelihood/likelihood.json").read_text())
        costs = json.loads((R / "costs.json").read_text())
        f = load(f"data/features/{d}_m100.npz", man_path)
        ev = f["split"] == "eval"
        texts = {e["id"]: e["text"] for e in manifest["examples"]}
        latest = latest_years([texts[i] for i in np.asarray(f["ids"])[ev]])
        cont, rule = date_scores(latest)
        y, grp = f["label"][ev], f["pair"][ev]
        date = paired_ci({"Date-only (continuous)": cont, "Date-only (rule: no year >= 2021)": rule}, y, grp)
        for k, s in (("Date-only (continuous)", cont), ("Date-only (rule: no year >= 2021)", rule)):
            date[k]["tpr5"] = tpr_at(s, y)
        recent = np.array([yr is not None and yr >= CUTOFF for yr in latest])
        res = {
            "domain": manifest["domain"], "split": manifest["split"], "shot_words": manifest["shot_words"],
            "n_eval": int(ev.sum()), "n_eval_members": int(y.sum()), "frozen_from": ad.get("frozen_from"),
            "chosen": ad["chosen"],
            "uniform_curve": ad["uniform_curve_eval"],
            "policies": {M: {k: {kk: v[kk] for kk in ("auroc", "auroc_sd_reps", "tpr5", "delta_vs_uniform", "delta_lo", "delta_hi")}
                             for k, v in b["summary"].items()} for M, b in ad["budgets"].items()},
            "split_half_rel_mse": {M: b["precision_eval"] for M, b in ad["budgets"].items() if b["precision_eval"]},
            "gray_box_eval": {k: lk["eval"][v] for k, v in GRAY.items()},
            "wpmia_m100_eval": lk["eval"]["WPMIA (black-box, kernel, M=100)"],
            "date_only": date,
            "share_with_year_ge_cutoff": {"members": float(recent[y == 1].mean()), "nonmembers": float(recent[y == 0].mean())},
            "costs": {k: costs[k] for k in ("queries", "generated_tokens", "gpu_hours_total", "gpus",
                                            "cumulative_seconds_per_text_condition")},
            "table16_published": TABLE16.get(d)}
        p0 = R / "p0/p0.json"
        if p0.exists():  # descriptive decomposition (Table 3 analogue) and γ sweep, eval
            e = json.loads(p0.read_text())["eval"]
            res["components_eval"] = {k: e["table3"]["sum"][k] for k in ("LL", "NP_seq", "WPMIA")}
            res["components_eval"]["LL_mean"] = e["table3"]["mean"]["LL"]  # summed LL is length-confounded
            res["gamma_sweep_eval"] = e["sensitivity"]["gamma"]
        out[d] = res
        p = res["policies"]
        print(f"{d}: n={res['n_eval']} | WPMIA M=100 {100*res['wpmia_m100_eval']['value']:.1f} | " +
              " | ".join(f"M_u={M}: uniform {100*p[M]['uniform']['auroc']:.1f}, influence {p[M]['influence']['delta_vs_uniform']*100:+.1f} "
                         f"[{100*p[M]['influence']['delta_lo']:+.1f},{100*p[M]['influence']['delta_hi']:+.1f}]" for M in p) +
              f" | date-only {100*date['Date-only (continuous)']['value']:.1f}")
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
