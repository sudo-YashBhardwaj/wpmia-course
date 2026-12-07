"""The presentation figures, from the JSON outputs only (results/final/*.png).

1. published_vs_reproduced  Table 3 / Table 4 cells: paper vs ours (bootstrap 95% CI).
2. budget_truncation        valid random M-subsets vs the authors' frequency-sorted truncation.
3. coverage_precision       equal-budget designs (6.9B seed 0, eval).
4. allocation_gain          influence − uniform AUROC (paired 95% CI) across every setting.
5. temporal_confounding     years by class; date-only baselines vs WPMIA.
6. mimir                    MIMIR: every score at M = 100 with CIs vs Table 16; date-only control.
7. mimir_160m_audit         Table 16's 160M WPMIA values vs the authors' released run at the stated setting.

    python -m experiments.final_figures
"""

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

C = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac"]  # categorical order, CVD-checked
GRAY = "#8a8a8a"
# Fig. 3b of the paper, digitized (about ±0.5 AUROC); it has no table
FIG3B_DIGITIZED = {10: 69.1, 20: 71.9, 30: 74.4, 40: 78.2, 50: 81.9, 60: 83.6, 70: 84.0, 80: 84.4, 90: 84.8, 100: 84.8}
R, OUT = Path("results"), Path("results/final")
WIKI = {"p69b_s0": "Pythia-6.9B, seed 0", "p69b_s1": "Pythia-6.9B, seed 1", "p28b_s0": "Pythia-2.8B"}
MIMIR = {"mimir-wiki7": "MIMIR Wikipedia", "mimir-pmc7": "MIMIR PubMed Central", "mimir-wiki13": "MIMIR Wikipedia, 13-gram/0.8"}


def j(path):
    p = R / path
    return json.loads(p.read_text()) if p.exists() else None


def style(ax, xlabel, ylabel):
    ax.grid(True, color="#e6e6e6", linewidth=0.8)
    ax.set_axisbelow(True)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)


def save(fig, name):
    fig.tight_layout()
    fig.savefig(OUT / f"{name}.png", dpi=220)
    plt.close(fig)


def fig_published(p0s):
    pub = p0s["p69b_s0"]["published"]
    rows = [("LL", "table3", "LL"), ("+ non-member prefix (sequence)", "table3", "NP_seq"),
            ("+ non-member prefix (word)", "table3", "NP_word"), ("+ member prefix (word)", "table3", "MP_word"),
            ("WPMIA", "table3", "WPMIA"), ("Exact match + both prefixes", "table4", "exact|MP"),
            ("Cosine + both prefixes", "table4", "cosine|MP")]
    fig, ax = plt.subplots(figsize=(7.6, 3.6))
    y = np.arange(len(rows))[::-1]
    for i, (c, name) in enumerate((("p69b_s0", "Ours, seed 0"), ("p69b_s1", "Ours, seed 1"))):
        if c not in p0s:
            continue
        cells = [p0s[c]["all"][t]["sum"][k] if t == "table3" else p0s[c]["all"][t][k] for _, t, k in rows]
        v = np.array([100 * x["value"] for x in cells])
        err = np.array([[100 * (x["value"] - x["lo"]) for x in cells], [100 * (x["hi"] - x["value"]) for x in cells]])
        ax.errorbar(v, y + (0.12 if i == 0 else -0.12), xerr=err, fmt="o", color=C[i], ms=5, lw=1.2, capsize=2, label=name)
    ax.plot([pub[t][k] for _, t, k in rows], y, "D", color=GRAY, ms=6, label="Published (Tables 3, 4)", zorder=3)
    ax.set_yticks(y, [r[0] for r in rows], fontsize=8)
    style(ax, "AUROC (%), WikiMIA-32, Pythia-6.9B, all 760 texts", "")
    ax.axvline(50, color=GRAY, lw=0.8, ls=":")
    ax.legend(fontsize=7.5, frameon=False, loc="upper left", bbox_to_anchor=(1.0, 1.0))
    ax.set_title("Published values fall inside our 95% bootstrap CIs", fontsize=10)
    save(fig, "1_published_vs_reproduced")


def fig_budget(p0s):
    fig, ax = plt.subplots(figsize=(6.4, 3.9))
    for i, (c, name) in enumerate(WIKI.items()):
        if c not in p0s:
            continue
        rows = p0s[c]["all"]["budget_curve"]
        M = [r["M"] for r in rows]
        ax.plot(M, [100 * r["random_subset_auroc_mean"] for r in rows], "-o", color=C[i], lw=2, ms=4,
                label=f"{name}: random M-subsets")
        ax.plot(M, [100 * r["truncated_auroc"] for r in rows], "--", color=C[i], lw=1.4,
                label=f"{name}: authors' truncation")
    t13 = p0s["p69b_s0"]["published"]["table13"]
    ks = sorted(int(k) for k in t13)
    ax.errorbar(ks, [t13[str(k)][0] for k in ks], yerr=[t13[str(k)][1] for k in ks], fmt="D", color=GRAY, ms=4,
                capsize=2, lw=1, label="Published Table 13 (6.9B, 5 seeds)")
    style(ax, "Samples per position and condition (M)", "AUROC (%), all 760 texts")
    ax.legend(fontsize=7, frameon=False, loc="lower right")
    ax.set_title("The published budget curve is a truncation artifact", fontsize=10)
    save(fig, "2_budget_truncation")


def fig_coverage(cov):
    labels = {"all_1": "all positions, b samples", "stratified_0.5": "½ positions (stratified), 2b",
              "suffix_0.5": "½ positions (last half), 2b", "stratified_0.25": "¼ positions (stratified), 4b",
              "suffix_0.25": "¼ positions (last quarter), 4b"}
    bs = sorted(int(b) for b in cov["budgets"])
    fig, ax = plt.subplots(figsize=(6.4, 3.8))
    for i, k in enumerate(labels):
        s = [cov["budgets"][str(b)]["summary"][k] for b in bs]
        ax.errorbar(bs, [100 * x["auroc"] for x in s],
                    yerr=[[100 * (x["auroc"] - x["auroc_lo"]) for x in s], [100 * (x["auroc_hi"] - x["auroc"]) for x in s]],
                    fmt="-o", color=C[i], lw=2, ms=5, capsize=2, label=labels[k])
    ax.set_xticks(bs, [f"b = {b}" for b in bs])
    style(ax, "Equal query budget per text: 3 × positions × b", "AUROC (%), eval (n = 690)")
    ax.legend(fontsize=7.5, frameon=False, loc="upper left", bbox_to_anchor=(1.0, 1.0))
    ax.set_title("Coverage beats precision (Pythia-6.9B, seed 0)", fontsize=10)
    save(fig, "3_coverage_precision")


def gain_rows():
    """(group, label, {M_u: summary-entry of influence vs uniform})."""
    rows = []
    for c, name in WIKI.items():
        ad = j(f"{c}/adaptive/adaptive.json")
        if ad:
            rows.append(("WikiMIA, all texts", f"WikiMIA {name}", {M: b["summary"]["influence"] for M, b in ad["budgets"].items()}))
    for c, name in WIKI.items():
        sh = j(f"{c}/shift/shift.json")
        if sh:
            rows.append(("WikiMIA, digit positions removed", f"WikiMIA {name}, no digits",
                         {M: s["influence"] for M, s in sh["eval_no_digits"]["adaptive"].items()}))
    for c, name in WIKI.items():
        co = j(f"{c}/confounding/confounding.json")
        if co:
            rows.append(("WikiMIA, texts with no year at all", f"WikiMIA {name}, no-year texts",
                         {M: s["influence"] for M, s in co["cohort_adaptive"]["no_year_at_all"]["budgets"].items()}))
    ext = j("mimir/external.json") or {}
    for d, name in MIMIR.items():
        if d in ext:
            rows.append(("MIMIR (Pythia-2.8B-deduped, frozen policy; WPMIA itself at chance)", name,
                         {M: p["influence"] for M, p in ext[d]["policies"].items()}))
    return rows


def fig_gain():
    rows = gain_rows()
    budgets = ["10", "20", "40"]
    fig, axes = plt.subplots(1, 3, figsize=(11, 0.32 * len(rows) + 1.8), sharey=True, sharex=True)
    y = np.arange(len(rows))[::-1]
    groups = [g for g, _, _ in rows]
    colors = {g: C[i % len(C)] for i, g in enumerate(dict.fromkeys(groups))}
    for ax, M in zip(axes, budgets):
        for yi, (g, name, d) in zip(y, rows):
            s = d[M]
            ax.errorbar(100 * s["delta_vs_uniform"], yi, xerr=[[100 * (s["delta_vs_uniform"] - s["delta_lo"])],
                                                                [100 * (s["delta_hi"] - s["delta_vs_uniform"])]],
                        fmt="o", color=colors[g], ms=4.5, lw=1.3, capsize=2)
        ax.axvline(0, color=GRAY, lw=1)
        style(ax, "", "")
        ax.set_title(f"budget M = {M}", fontsize=9)
        ax.grid(axis="y", visible=False)
    axes[0].set_yticks(y, [f"{name}" for _, name, _ in rows], fontsize=7.5)
    for g, col in colors.items():  # group labels as a legend: identity is not color-alone (labels carry it)
        axes[-1].plot([], [], "o", color=col, label=g)
    axes[-1].legend(fontsize=7, frameon=False, loc="upper left", bbox_to_anchor=(1.0, 1.0))
    fig.supxlabel("Δ AUROC, influence-guided minus uniform (points; paired 95% CI)", fontsize=9)
    fig.suptitle("Does influence-guided allocation help at equal query budget?", fontsize=10)
    save(fig, "4_allocation_gain")


def fig_confounding(co, sh):
    bins = list(co["latest_year_by_class"])
    mem = [co["latest_year_by_class"][b]["members"] for b in bins]
    non = [co["latest_year_by_class"][b]["nonmembers"] for b in bins]
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(10, 3.6), gridspec_kw={"width_ratios": [1.1, 1]})
    x = np.arange(len(bins))
    a1.bar(x - 0.2, mem, 0.38, color=C[0], label="members")
    a1.bar(x + 0.2, non, 0.38, color=C[1], label="non-members")
    a1.set_xticks(x, bins, rotation=30, fontsize=8)
    style(a1, "Latest year mentioned in the text", "Texts (WikiMIA-32, n = 760)")
    a1.grid(axis="x", visible=False)
    a1.legend(fontsize=8, frameon=False)
    a1.set_title("Members never mention a year after 2016", fontsize=10)
    d, cohorts = co["date_baseline"], co["cohorts"]
    rows = [("Date only: latest year (no model)", d["continuous"]["auroc"], None),
            ("Date only: 'mentions a year ≥ 2021'", d["rule_no_year_ge_cutoff"]["auroc"], None),
            ("WPMIA, all positions", sh["all"]["wpmia_all_positions"], None),
            ("WPMIA, digit positions removed", sh["all"]["wpmia_without_digit_positions"]["auroc"], None),
            ("WPMIA, texts with no year (52 + 52)", cohorts["no_year_at_all"]["scores"]["WPMIA (MC)"]["value"],
             cohorts["no_year_at_all"]["scores"]["WPMIA (MC)"]),
            ("Unprefixed LL, texts with no year", cohorts["no_year_at_all"]["scores"]["LL (MC)"]["value"],
             cohorts["no_year_at_all"]["scores"]["LL (MC)"])]
    y = np.arange(len(rows))[::-1]
    for yi, (name, v, ci) in zip(y, rows):
        col = GRAY if name.startswith("Date") else C[0]
        a2.barh(yi, 100 * v - 50, left=50, height=0.55, color=col)
        if ci:
            a2.errorbar(100 * v, yi, xerr=[[100 * (v - ci["lo"])], [100 * (ci["hi"] - v)]], fmt="none", color="#333", lw=1, capsize=2)
        a2.text(min(100 * v, 97) + 0.8 if not ci else 100 * ci["hi"] + 0.8, yi, f"{100 * v:.1f}", va="center", fontsize=8)
    a2.set_yticks(y, [r[0] for r in rows], fontsize=8)
    a2.set_xlim(50, 102)
    style(a2, "AUROC (%), Pythia-6.9B seed 0", "")
    a2.grid(axis="y", visible=False)
    a2.set_title("Dates carry most of the signal", fontsize=10)
    save(fig, "5_temporal_confounding")


def fig_mimir(ext):
    """Per domain: AUROC with 95% CI of every score at M = 100 (eval), grouped as gray-box exact logits,
    black-box MC estimates and the model-free control; published Table 16 values as open diamonds."""
    doms = [d for d in ("mimir-wiki7", "mimir-pmc7") if d in ext]
    rows = [("Loss", "gray", lambda e: e["gray_box_eval"]["Loss"], "Loss"),
            ("Min-K% 20%", "gray", lambda e: e["gray_box_eval"]["Min-K%"], "Min-K%"),
            ("Min-K%++ 20%", "gray", lambda e: e["gray_box_eval"]["Min-K%++"], "Min-K%++"),
            ("Exact LL", "gray", lambda e: e["gray_box_eval"]["Exact LL"], None),
            ("Exact + non-member prefix (γ = 0)", "gray", lambda e: e["gray_box_eval"]["Exact NP_seq"], None),
            ("Exact contrast (γ = 1)", "gray", lambda e: e["gray_box_eval"]["Exact contrast"], None),
            ("MC LL (averaged)", "black", lambda e: e["components_eval"]["LL_mean"], None),
            ("MC + non-member prefix (γ = 0)", "black", lambda e: e["components_eval"]["NP_seq"], None),
            ("WPMIA (MC, γ = 1)", "black", lambda e: e["wpmia_m100_eval"], "WPMIA"),
            ("Date only (no model)", "control", lambda e: e["date_only"]["Date-only (continuous)"], None)]
    col = {"gray": C[0], "black": C[1], "control": GRAY}
    lab = {"gray": "gray-box: exact log-probabilities", "black": "black-box: sampled estimate (M = 100)",
           "control": "control: years in the text"}
    fig, axes = plt.subplots(1, len(doms), figsize=(4.6 * len(doms) + 1.6, 4.0), sharey=True, squeeze=False)
    y = np.arange(len(rows))[::-1]
    for ax, d in zip(axes[0], doms):
        e = ext[d]
        seen = set()
        for yi, (name, kind, get, pubkey) in zip(y, rows):
            v = get(e)
            ax.errorbar(100 * v["value"], yi, xerr=[[100 * (v["value"] - v["lo"])], [100 * (v["hi"] - v["value"])]],
                        fmt="o", color=col[kind], ms=5, lw=1.2, capsize=2, label=None if kind in seen else lab[kind])
            seen.add(kind)
            if pubkey and e["table16_published"]:
                ax.plot(e["table16_published"][pubkey], yi, "D", mfc="none", mec="#222", ms=6, mew=1.1,
                        label="published (Table 16, 2.8B)" if pubkey == "Loss" else None, zorder=3)
        ax.axvline(50, color=GRAY, lw=0.8, ls=":")
        ax.set_yticks(y, [r[0] for r in rows], fontsize=8)
        style(ax, f"AUROC (%), eval (n = {e['n_eval']})", "")
        ax.set_xlim(35, 90)
        ax.set_title(MIMIR[d], fontsize=9.5)
    axes[0][-1].legend(fontsize=7, frameon=False, loc="upper left", bbox_to_anchor=(1.0, 1.0))
    fig.suptitle("MIMIR (Pythia-2.8B-deduped): likelihood scores reproduce Table 16; the prefix contrast is at chance",
                 fontsize=10)
    save(fig, "6_mimir")


def fig_audit(au):
    """Pythia-160M, per MIMIR domain: Table 16's WPMIA value against the authors' released run at the paper's
    stated setting (τ = 0.2, γ = 1); right: the released setting that equals the published value."""
    names = {"wikipedia_(en)": "Wikipedia", "github": "GitHub", "pile_cc": "Pile-CC", "pubmed_central": "PubMed Central",
             "arxiv": "ArXiv", "dm_mathematics": "DM Mathematics", "hackernews": "HackerNews"}
    doms = au["domains"]
    def settings(keys):  # "tau=0.5,gamma=0.25", "tau=0.5,gamma=0.5" -> "τ 0.5, γ 0.25 / 0.5"
        by_tau = {}
        for k in keys:
            t, g = (x.split("=")[1] for x in k.split(","))
            by_tau.setdefault(t, []).append(g)
        return "; ".join(f"τ {t}, γ {' / '.join(g)}" for t, g in by_tau.items())

    rows = [(names[d], v["published"], v["default"], settings(v["published_settings"])) for d, v in doms.items()]
    rows.append(("Average", au["average"]["published"], au["average"]["default"], ""))
    y = np.r_[np.arange(len(rows) - 1, 0, -1) + 0.4, 0]
    fig, ax = plt.subplots(figsize=(7.4, 4.0))
    for yi, (_, pub, dflt, s) in zip(y, rows):
        ax.plot([dflt, pub], [yi, yi], color="#c8c8c8", lw=1.6, zorder=1)
        ax.plot(dflt, yi, "o", color=C[1], ms=7, mec="white", mew=1.0, zorder=2)
        ax.plot(pub, yi, "D", mfc="white", mec="#222", ms=7, mew=1.3, zorder=3)
        ax.text(101, yi, s, va="center", fontsize=7.5, color="#555")
    ax.text(101, y[0] + 0.55, "setting that gives it", va="bottom", fontsize=7.5, color="#555", style="italic")
    ax.axvline(50, color=GRAY, lw=0.8, ls=":")
    ax.axhline(0.7, color="#e6e6e6", lw=0.8)
    ax.set_yticks(y, [r[0] for r in rows], fontsize=8.5)
    ax.get_yticklabels()[-1].set_fontweight("bold")
    style(ax, "AUROC (%), Pythia-160M, MIMIR 7-gram/0.2", "")
    ax.grid(False, axis="y")
    ax.set_xlim(30, 100)
    ax.set_ylim(-0.6, y[0] + 0.6)
    ax.plot([], [], "D", mfc="white", mec="#222", ms=7, mew=1.3, ls="none",
            label="published (Table 16) = best of the 25 released τ/γ settings")
    ax.plot([], [], "o", color=C[1], ms=7, mec="white", ls="none",
            label="authors' released run at the stated setting (τ = 0.2, γ = 1)")
    ax.plot([], [], color=GRAY, lw=0.8, ls=":", label="chance")
    ax.legend(fontsize=7.5, frameon=False, loc="upper center", bbox_to_anchor=(0.5, -0.2), ncol=1)
    ax.set_title("Pythia-160M on MIMIR: every published WPMIA value is the best of the 25 released τ/γ settings.\n"
                 f"At the stated setting the authors' released run averages {au['average']['default']:.1f} "
                 f"(published: {au['average']['published']:.1f}).", fontsize=9, loc="left", pad=16)
    save(fig, "7_mimir_160m_audit")


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    p0s = {c: j(f"{c}/p0/p0.json") for c in WIKI if j(f"{c}/p0/p0.json")}
    fig_published(p0s)
    fig_budget(p0s)
    fig_coverage(j("p69b_s0/coverage/coverage.json"))
    fig_gain()
    fig_confounding(j("p69b_s0/confounding/confounding.json"), j("p69b_s0/shift/shift.json"))
    ext = j("mimir/external.json")
    if ext:
        fig_mimir(ext)
    au = j("mimir/audit_160m.json")
    if au:
        fig_audit(au)
    print("figures:", sorted(p.name for p in OUT.glob("*.png")))


if __name__ == "__main__":
    main()
