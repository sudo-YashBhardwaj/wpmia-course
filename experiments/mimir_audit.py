"""Post hoc audit of the WPMIA values in the paper's Table 16 (MIMIR, ngram_7_0.2). AUROC in %.

`published` needs only files in git. It compares Table 16's Pythia-160M WPMIA row with the authors'
released τ/γ sweep (upstream/logs/wpmia/mimir_ngram_7_0.2_pythia-160m_wpmia_sweep.csv). For each domain
it reports the published value, the sweep's best value and setting, the rank of the published value
among the 25 settings, and the sweep at the paper's stated setting (τ = 0.2, γ = 1). The author code
scores every setting on the same cached evaluation records, with no calibration split (FINDINGS §5).

`grid` needs the caches (step 2 of the README) and data/diag (step 3). It runs the same 25 settings on
our Pythia-2.8B-deduped sampled estimates (eval), and the γ grid of the exact-logit diagnostic. It is
descriptive: nothing is selected from it.

    python -m experiments.mimir_audit published --out results/mimir/audit_160m.json
    python -m experiments.mimir_audit grid --out results/mimir/audit_2p8b.json
"""

import argparse
import csv
import glob
import json
from pathlib import Path

from experiments.common import load, subset
from experiments.external import TABLE16
from experiments.reproduce import ll_all
from wpmia.metrics import auroc
from wpmia.scoring import membership_scores

SWEEP = "upstream/logs/wpmia/mimir_ngram_7_0.2_pythia-160m_wpmia_sweep.csv"
TAUS = (0.03, 0.05, 0.1, 0.2, 0.5)  # the sweep script's defaults (run_wpmia_mimir_tau_gamma_sweep.sh:26-27)
GAMMAS = (0.0, 0.25, 0.5, 0.75, 1.0)
DEFAULT = (0.2, 1.0)  # Table 10 (τ) and Sec. 4.3 (γ = 1.0 "in all experiments")
# Table 16, WPMIA row, Pythia-160M column; the paper's average over the seven domains is 71.1
TABLE16_160M = {"wikipedia_(en)": 62.4, "github": 87.4, "pile_cc": 52.6, "pubmed_central": 74.5,
                "arxiv": 74.4, "dm_mathematics": 91.6, "hackernews": 54.7}


def key(tau, gamma):
    return f"tau={tau:g},gamma={gamma:g}"


def summarize_grid(grid):
    best = max(grid.values())
    return {"default": grid[key(*DEFAULT)], "best": best, "best_settings": [k for k, v in grid.items() if v == best],
            "grid": grid}


def published():
    rows = [r for r in csv.DictReader(open(SWEEP)) if r["benchmark"] == "mimir" and r["model"] == "pythia-160m"]
    assert all(r["status"] == "ok" for r in rows), "incomplete sweep"
    out = {}
    for dom, pub in TABLE16_160M.items():
        grid = {key(float(r["tau"]), float(r["gamma"])): float(r["auc_pct"]) for r in rows if r["sub_dataset"] == dom}
        assert sorted(grid) == sorted(key(t, g) for t in TAUS for g in GAMMAS), f"{dom}: not the 5 × 5 grid"
        assert len({r["output_dir"] for r in rows if r["sub_dataset"] == dom}) == 1, f"{dom}: several caches"
        res = summarize_grid(grid)
        res.update(published=pub, published_rank=1 + sum(v > pub for v in grid.values()),
                   published_settings=[k for k, v in grid.items() if v == pub])
        out[dom] = res
        print(f"{dom:15} published {pub:5.1f}  best {res['best']:5.1f} {res['best_settings']}  "
              f"rank {res['published_rank']}/25  at τ 0.2, γ 1: {res['default']:5.1f}")
    mean = lambda k: sum(v[k] for v in out.values()) / len(out)
    avg = {"published": mean("published"), "best": mean("best"), "default": mean("default")}
    print("average: published {published:.2f}, best {best:.2f}, at τ 0.2, γ 1 {default:.2f}".format(**avg))
    return {"unit": "AUROC (%)", "source": SWEEP, "stated_setting": key(*DEFAULT), "domains": out, "average": avg}


def grid():
    mc = {}
    for d in ("mimir-wiki7", "mimir-pmc7", "mimir-wiki13"):
        man = next(p for p in (f"manifests/mimir/{d}-eval.json", f"manifests/mimir/{d}.json") if Path(p).exists())
        f = load(f"data/features/{d}_m100.npz", man)
        f = subset(f, f["split"] == "eval")
        g = {}
        for t in TAUS:
            ll = ll_all(f, tau=t)
            for gm in GAMMAS:
                g[key(t, gm)] = 100 * auroc(membership_scores(ll, f["offsets"], gamma=gm)["WPMIA"], f["label"])
        mc[d] = {"n": len(f["label"]), "table16_wpmia_2p8b": TABLE16.get(d, {}).get("WPMIA"), **summarize_grid(g)}
        print(f"MC {d:13} at τ 0.2, γ 1: {mc[d]['default']:.1f}  best {mc[d]['best']:.1f} {mc[d]['best_settings']}")
    exact = {}
    for path in sorted(glob.glob("data/diag/*.json")):
        d = json.loads(Path(path).read_text())
        rows, name = d["rows"], f"{d['manifest']}|{d['prefixes']}|{d['model'].split('/')[-1]}"
        y = [r["label"] for r in rows]
        L0, Lnm, Lm = ([r[c] for r in rows] for c in ("none", "nonmember", "member"))
        exact[name] = {f"gamma={gm:g}": 100 * auroc([(a - gm * b) / c for a, b, c in zip(Lnm, Lm, L0)], y)
                       for gm in GAMMAS}
        print(f"exact {name:38}", {k: round(v, 1) for k, v in exact[name].items()})
    return {"unit": "AUROC (%)", "split": "eval", "stated_setting": key(*DEFAULT), "mc_grid": mc, "exact_gamma": exact}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("part", choices=("published", "grid"))
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    res = published() if a.part == "published" else grid()
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(json.dumps(res, indent=1, ensure_ascii=False))


if __name__ == "__main__":
    main()
