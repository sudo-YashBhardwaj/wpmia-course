"""Collect the key numbers of every campaign into results/summary.md, straight from the JSON
outputs (no hand-copied values). AUROC in %; Δ are paired differences with 95% document
bootstrap CIs; policy and design results average 20 random sample orders of one cache.

    python -m experiments.summary
"""

import json
from pathlib import Path

import numpy as np

R = Path("results")
CAMPAIGNS = {"p69b_s0": "6.9B seed 0", "p69b_s1": "6.9B seed 1", "p28b_s0": "2.8B seed 0"}


def j(path):
    p = R / path
    return json.loads(p.read_text()) if p.exists() else None


def pct(x):
    return "–" if x is None else f"{100 * x:.1f}"


def delta(v, ref):
    return f"{100 * v['delta_vs_' + ref]:+.1f} [{100 * v['delta_lo']:+.1f}, {100 * v['delta_hi']:+.1f}]"


def table(head, rows):
    out = ["| " + " | ".join(head) + " |", "|" + "---|" * len(head)]
    out += ["| " + " | ".join(str(c) for c in r) + " |" for r in rows]
    return "\n".join(out) + "\n"


def matched_uniform(ad, auroc):
    """Uniform budget M whose (monotone envelope of the) eval AUROC equals `auroc`."""
    cur = ad["uniform_curve_eval"]
    M = np.array(sorted(int(k) for k in cur))
    A = np.maximum.accumulate([cur[str(m)]["auroc"] for m in M])
    return "> 100" if auroc > A[-1] else f"≈ {np.interp(auroc, A, M):.0f}"


def ci(v, key="value"):
    return f"{pct(v[key])} [{pct(v['lo'])}, {pct(v['hi'])}]"


def post_hoc_sections(camps):
    md = []
    cos = {c: j(f"{c}/confounding/confounding.json") for c in camps}
    if all(cos.values()):
        md.append("## Post hoc: temporal confounding in WikiMIA-32\n")
        co = cos["p69b_s0"]
        rows = [[b, v["members"], v["nonmembers"]] for b, v in co["latest_year_by_class"].items()]
        md.append("*Latest year mentioned, by class (all 760)*\n\n" + table(["latest year", "members", "non-members"], rows))
        d = co["date_baseline"]
        md.append(f"Date-only baselines (no model; label-free imputation): minus latest year with no-year texts at the "
                  f"median year: AUROC {pct(d['continuous']['auroc'])} (reversed {pct(d['continuous']['auroc_reversed'])}), "
                  f"TPR@5% {pct(d['continuous']['tpr5'])}; rule 'mentions a year ≥ {co['cutoff']}': AUROC "
                  f"{pct(d['rule_no_year_ge_cutoff']['auroc'])}, flags {d['rule_no_year_ge_cutoff']['nonmembers_flagged']}/"
                  f"{d['rule_no_year_ge_cutoff']['n_nonmembers']} non-members and {d['rule_no_year_ge_cutoff']['members_flagged']} members.\n")
        ag = co["agreement_with_wpmia"]
        md.append(f"Agreement with WPMIA (6.9B seed 0): Spearman {ag['spearman_all']:.2f} (members {ag['spearman_members']:.2f}, "
                  f"non-members {ag['spearman_nonmembers']:.2f}); decision agreement {pct(ag['decision_agreement_wpmia_median_vs_rule'])}% "
                  f"(κ {ag['cohen_kappa']:.2f}); among non-members WPMIA ranks undated above dated texts with AUROC "
                  f"{pct(ag['nonmembers_auroc_undated_vs_dated'])}.\n")
        for name, title in (("no_year_ge_cutoff", "Cohort without a year ≥ 2021"), ("no_year_at_all", "Cohort with no year at all")):
            first = cos["p69b_s0"]["cohorts"][name]
            keys = list(first["scores"])
            rows = [[k] + [ci(cos[c]["cohorts"][name]["scores"][k]) for c in camps] for k in keys]
            md.append(f"*{title} ({first['n_members']} members, {first['n_nonmembers']} non-members; AUROC, pair bootstrap)*\n\n"
                      + table(["score"] + list(camps.values()), rows))
            rows = [[M, pol] + [delta(cos[c]["cohort_adaptive"][name]["budgets"][M][pol], "uniform") for c in camps]
                    for M in ("10", "20", "40") for pol in ("influence", "variability", "random")]
            ca = cos["p69b_s0"]["cohort_adaptive"][name]
            md.append(f"*{title}, eval part (n = {ca['n']}, {ca['n_nonmembers']} non-members): Δ vs. uniform*\n\n"
                      + table(["M_u", "policy"] + list(camps.values()), rows))
        md.append("## Post hoc: prefix conditioning with and without digit-bearing positions (all 760)\n")
        rows = []
        for c in camps:
            for key, pc in cos[c]["prefix_conditioning"].items():
                src, tag = key.split("/")
                v = pc["vs_LL"]
                rows.append([camps[c], src, tag.replace("_", " "), pct(v["LL"]["value"]), pct(v["NP_seq"]["value"]),
                             pct(v["WPMIA"]["value"]), delta({**v["NP_seq"], "delta_vs_LL": v["NP_seq"]["delta"]}, "LL"),
                             delta({**pc["WPMIA_vs_NP_seq"], "delta_vs_NP": pc["WPMIA_vs_NP_seq"]["delta"]}, "NP")])
        md.append(table(["campaign", "source", "positions", "LL", "NP_seq", "WPMIA", "NP_seq − LL", "WPMIA − NP_seq"], rows))
    chk = j("adaptive_check.json")
    if chk:
        md.append("## Adaptive allocation: CI re-derivation and wall-clock cost model\n")
        rows = []
        for c, r in chk.items():
            cm = r["cost_model"]
            for M, b in r["budgets"].items():
                rows.append([CAMPAIGNS.get(c, c), M, f"{100*b['delta']:+.2f}",
                             f"[{100*b['ci_independent_bootstrap'][0]:+.2f}, {100*b['ci_independent_bootstrap'][1]:+.2f}]",
                             f"[{100*b['ci_stored'][0]:+.2f}, {100*b['ci_stored'][1]:+.2f}]",
                             f"{100*b['share_of_orders_influence_better']:.0f}%", f"{b['matched_uniform_budget']:.1f}",
                             f"{100*b['query_saving']:.0f}%", f"{100*b['wallclock_saving']:+.0f}%",
                             f"a={cm['a_seconds']:.3f}s, b={1000*cm['b_seconds_per_sample']:.1f}ms"])
        md.append("Wall-clock = cost model t = a + b·samples per call fitted to measured stage timings; the adaptive policy "
                  "makes two calls (pilot, rest). Not a live adaptive run.\n\n" +
                  table(["campaign", "M_u", "Δ AUROC", "CI (independent bootstrap)", "CI (stored)", "orders better",
                         "matched uniform M", "query saving", "wall-clock saving", "cost model"], rows))
    return md


def mimir_sections():
    ext = j("mimir/external.json")
    if not ext:
        return []
    md = ["## MIMIR external validation (Pythia-2.8B-deduped, policy frozen from WikiMIA)\n",
          "Protocol (frozen before sampling): ngram_7_0.2; author split (seed 42, 10 + 10 shots); shots cut to their "
          "first 100 words so that every context fits 2,048 tokens (targets untruncated); 250 + 250 eval texts per "
          "domain; M = 100, top-k 20, τ = 0.2, ε = 1e-8, γ = 1; influence/variability m0 = 2, κ = 8 from the WikiMIA "
          "Pythia-2.8B dev tuning. Table 16 values used full 10-shot prefixes (beyond the 2,048-token window), "
          "all pairs, and the non-deduped models of the author scripts, so they are context, not a like-for-like target. "
          "The 13-gram/0.8 filter check reuses the Wikipedia eval members with 250 new non-members; its cost row covers "
          "all 500 texts (new sampling: half of it).\n"]
    names = {"mimir-wiki7": "Wikipedia", "mimir-pmc7": "PubMed Central", "mimir-wiki13": "Wikipedia 13-gram/0.8"}
    doms = [d for d in names if d in ext]
    rows = []
    for M in ("10", "20", "40"):
        for pol in ("uniform", "influence", "variability", "random"):
            rows.append([M, pol] + [(f"{pct(ext[d]['policies'][M][pol]['auroc'])}"
                                     + ("" if pol == "uniform" else f" ({delta(ext[d]['policies'][M][pol], 'uniform')})")
                                     + f", TPR@5 {pct(ext[d]['policies'][M][pol]['tpr5'])}") for d in doms])
    rows.append(["100", "uniform"] + [ci(ext[d]["wpmia_m100_eval"]) for d in doms])
    md.append("*AUROC (Δ vs. uniform, paired 95% CI) and TPR@5%FPR, eval*\n\n" + table(["M", "policy"] + [names[d] for d in doms], rows))
    rows = [["split-half rel. MSE, M_u=" + M + " (uniform → influence)"] +
            [(f"{ext[d]['split_half_rel_mse'][M]['uniform']:.3f} → {ext[d]['split_half_rel_mse'][M]['influence']:.3f}"
              if M in ext[d]["split_half_rel_mse"] else "–") for d in doms] for M in ("10", "20")]
    for k in ("Loss", "Min-K%", "Min-K%++", "Exact LL", "Exact NP_seq", "Exact contrast"):
        rows.append([k + " (gray-box)"] + [ci(ext[d]["gray_box_eval"][k]) for d in doms])
    if all("components_eval" in ext[d] for d in doms):
        for k, lab in (("LL", "MC LL, summed (author)"), ("LL_mean", "MC LL, averaged"), ("NP_seq", "MC NP_seq (γ = 0)"),
                       ("WPMIA", "MC WPMIA (γ = 1)")):
            rows.append([lab + ", black-box"] + [ci(ext[d]["components_eval"][k]) for d in doms])
        rows.append(["γ sweep, MC M = 100 (descriptive, eval): 0 / 0.5 / 1"] +
                    [" / ".join(pct(ext[d]["gamma_sweep_eval"][g]) for g in ("0.0", "0.5", "1.0")) for d in doms])
    for k in ("Date-only (continuous)", "Date-only (rule: no year >= 2021)"):
        rows.append([k] + [ci(ext[d]["date_only"][k]) for d in doms])
    rows.append(["texts with a year ≥ 2021 (members / non-members)"] +
                [f"{pct(ext[d]['share_with_year_ge_cutoff']['members'])}% / {pct(ext[d]['share_with_year_ge_cutoff']['nonmembers'])}%" for d in doms])
    rows.append(["Table 16 published, 2.8B: WPMIA / Loss / Min-K% / Min-K%++"] +
                [(" / ".join(str(ext[d]["table16_published"][k]) for k in ("WPMIA", "Loss", "Min-K%", "Min-K%++"))
                  if ext[d]["table16_published"] else "–") for d in doms])
    rows.append(["queries / generated tokens / GPU-h"] +
                [f"{ext[d]['costs']['queries']:,} / {ext[d]['costs']['generated_tokens']:,} / {ext[d]['costs']['gpu_hours_total']:.2f}" for d in doms])
    md.append(table(["", *[names[d] for d in doms]], rows))
    diag = j("mimir/diag.json")
    if diag:
        md.append("*Post hoc exact-logit diagnostic of the gap to Table 16 (eval; forward passes, no sampling). "
                  "`cut` = our 100-word shots; `full` = the authors' full 10-shot prefixes, which run past Pythia's "
                  "2,048 positions as in the author code.*\n")
        rows = [[k.split("|")[0].replace("mimir-", ""), k.split("|")[1], k.split("|")[2], v["max_context_tokens"],
                 ci(v["scores"]["LL"]), ci(v["scores"]["NP_seq"]), ci(v["scores"]["contrast"])] for k, v in sorted(diag.items())]
        md.append(table(["domain", "shots", "model", "max tokens", "LL", "NP_seq", "contrast (γ = 1)"], rows))
    num = j("mimir/contrast_numerics.json")
    if num:
        rel = num["mc_relative_prefix_effects"]
        md.append("*Size of the prefix effect and numerical fragility of the contrast.* Median |L_nm − L_m| / |L_0| "
                  "(MC, M = 100): " + ", ".join(f"{k} {100 * v['median_rel_contrast_numerator']:.2f}%" for k, v in rel.items())
                  + ". Two exact computations of the same token sequences (sampler path vs. one full forward pass, both "
                  "bf16) differ by a median of " + " / ".join(f"{num[d]['median_abs_diff_L']['nonmember']:.1f}" for d in ("mimir-wiki7", "mimir-pmc7"))
                  + " nats per summed log-likelihood (Wikipedia / PubMed, non-member prefix), against a median |L_nm − L_m| of "
                  + " / ".join(f"{num[d]['median_abs_Lnm_minus_Lm']:.1f}" for d in ("mimir-wiki7", "mimir-pmc7"))
                  + " nats; their per-text contrasts agree at Spearman "
                  + " / ".join(f"{num[d]['spearman_contrast']:.2f}" for d in ("mimir-wiki7", "mimir-pmc7")) + ".\n")
    return md


def setting(k):
    return k.replace("tau=", "τ ").replace(",gamma=", ", γ ")


def audit_sections():
    pub, grid = j("mimir/audit_160m.json"), j("mimir/audit_2p8b.json")
    if not pub:
        return []
    md = ["## Post hoc audit of Table 16's WPMIA values (MIMIR)\n",
          "*Verified, Pythia-160M.* Table 16's WPMIA row against the authors' released τ/γ sweep "
          f"(`{pub['source']}`). The author code scores all 25 settings on the same cached evaluation records, with "
          "no calibration split.\n"]
    rows = [[d, f"{v['published']:.1f}", f"{v['best']:.1f} ({' or '.join(setting(s) for s in v['best_settings'])})",
             f"{v['published_rank']} / 25", f"{v['default']:.1f}"] for d, v in pub["domains"].items()]
    a = pub["average"]
    rows.append(["average", f"{a['published']:.1f}", f"{a['best']:.1f}", "", f"{a['default']:.1f}"])
    md.append(table(["domain", "Table 16", "best of the 25 settings", "rank of the published value",
                     f"stated setting ({setting(pub['stated_setting'])})"], rows))
    if grid:
        names = {"mimir-wiki7": "Wikipedia", "mimir-pmc7": "PubMed Central", "mimir-wiki13": "Wikipedia 13-gram/0.8"}
        mc = grid["mc_grid"]
        md.append("*Descriptive, Pythia-2.8B-deduped (no author logs for this model).* The same 25 settings on our "
                  "sampled estimates (eval, M = 100, 100-word shots), then the γ grid of the exact-logit diagnostic.\n")
        rows = [["Table 16, WPMIA 2.8B"] + [str(mc[d]["table16_wpmia_2p8b"] or "–") for d in mc],
                [f"MC, stated setting ({setting(grid['stated_setting'])})"] + [f"{mc[d]['default']:.1f}" for d in mc],
                ["MC, best of the 25 settings"] + [f"{mc[d]['best']:.1f} ({' or '.join(setting(s) for s in mc[d]['best_settings'])})"
                                                    for d in mc]]
        md.append(table(["", *[names[d] for d in mc]], rows))
        ex = grid["exact_gamma"]
        gs = list(next(iter(ex.values())))
        rows = [[k.split("|")[0].replace("mimir-", ""), k.split("|")[1], k.split("|")[2]] + [f"{v[g]:.1f}" for g in gs]
                for k, v in sorted(ex.items())]
        md.append(table(["domain", "shots", "model", *[g.replace("gamma=", "γ = ") for g in gs]], rows))
    return md


def main():
    camps = {c: name for c, name in CAMPAIGNS.items() if j(f"{c}/p0/p0.json")}
    md = ["# WPMIA query-efficiency study: summary of results\n",
          "Generated by `python -m experiments.summary` from `results/*/…json`. WikiMIA-32, "
          "M=100, τ=0.2, γ=1. P0 is on all 760 texts; Experiments A and B are on eval (690), "
          "with settings chosen on dev (70).\n"]

    md.append("## P0: reproduction (all 760)\n")
    rows = []
    pub = j("p69b_s0/p0/p0.json")["published"]
    for key, label in (("LL", "LL"), ("NP_seq", "+NP (sequence)"), ("NP_word", "+NP (word)"),
                       ("MP_word", "+MP (word)"), ("WPMIA", "WPMIA")):
        rows.append([label, pub["table3"].get(key, "–")] +
                    [pct(j(f"{c}/p0/p0.json")["all"]["table3"]["sum"][key]["value"]) for c in camps])
    for key in ("exact|MP", "cosine|MP"):
        rows.append([f"Table 4: {key.replace('|', ', +')}", pub["table4"].get(key, "–")] +
                    [pct(j(f"{c}/p0/p0.json")["all"]["table4"][key]["value"]) for c in camps])
    for key in ("SimMIA", "SimMIA*"):
        rows.append([key, "–"] + [pct(j(f"{c}/p0/p0.json")["all"]["baselines"][key]["auroc"]) for c in camps])
    rows.append(["WPMIA TPR@5%FPR", "27.9"] + [pct(j(f"{c}/p0/p0.json")["all"]["table3_tpr5"]["sum"]["WPMIA"]) for c in camps])
    md.append(table(["Score", "Paper (6.9B)"] + list(camps.values()), rows))

    md.append("## Fig. 3b: AUROC vs. M, valid random subsets vs. the authors' truncation (all 760)\n")
    rows = []
    curves = {c: {r["M"]: r for r in j(f"{c}/p0/p0.json")["all"]["budget_curve"]} for c in camps}
    for M in sorted(curves[next(iter(camps))]):
        rows.append([M] + [f"{pct(curves[c][M]['random_subset_auroc_mean'])} ± {pct(curves[c][M]['random_subset_auroc_sd'])}"
                           f" / {pct(curves[c][M]['truncated_auroc'])}" for c in camps])
    md.append(table(["M"] + [f"{n}: random / truncated" for n in camps.values()], rows))

    md.append("## Experiment A: coverage vs. precision at equal budget (eval, Δ vs. all positions)\n")
    for tag, getter in (("all positions", lambda c: j(f"{c}/coverage/coverage.json")["budgets"]),
                        ("digit positions removed", lambda c: j(f"{c}/shift/shift.json")["eval_no_digits"]["coverage"])):
        rows = []
        for b in ("5", "10", "20"):
            for d in ("stratified_0.5", "suffix_0.5", "prefix_0.5"):
                cells = []
                for c in camps:
                    g = getter(c)
                    s = g[b]["summary"] if "summary" in g[b] else g[b]
                    cells.append(delta(s[d], "all_1") if d in s else "–")
                rows.append([b, d + (" (post hoc)" if d.startswith("prefix") else "")] + cells)
        md.append(f"*{tag}*\n\n" + table(["b", "design"] + list(camps.values()), rows))

    md.append("## Experiment B: adaptive allocation at equal budget (eval, Δ vs. uniform)\n")
    for tag, getter in (("all positions", lambda c: {k: v["summary"] for k, v in j(f"{c}/adaptive/adaptive.json")["budgets"].items()}),
                        ("digit positions removed", lambda c: j(f"{c}/shift/shift.json")["eval_no_digits"]["adaptive"])):
        rows = []
        for M_u in ("10", "20", "40"):
            for pol in ("influence", "variability", "random", "influence_pooled"):
                rows.append([M_u, pol] + [delta(getter(c)[M_u][pol], "uniform") for c in camps])
        md.append(f"*{tag}*\n\n" + table(["M_u", "policy"] + list(camps.values()), rows))
    rows = []
    for M_u in ("10", "20", "40"):
        cells = []
        for c in camps:
            ad = j(f"{c}/adaptive/adaptive.json")
            s = ad["budgets"][M_u]["summary"]
            cells.append(f"uniform {pct(s['uniform']['auroc'])} (M {matched_uniform(ad, s['uniform']['auroc'])}), "
                         f"influence {pct(s['influence']['auroc'])} (M {matched_uniform(ad, s['influence']['auroc'])})")
        rows.append([M_u] + cells)
    md.append("*Uniform budget matching each policy's AUROC* (interpolated on the eval uniform curve; "
              "imprecise where the curve is flat)\n\n" + table(["M_u"] + list(camps.values()), rows))
    rows = []
    for c in camps:
        sh = j(f"{c}/shift/shift.json")
        if sh:
            s = sh["influence_share_on_digit_positions"]
            rows.append([camps[c], pct(s["uniform"])] + [pct(s[f"influence_M_u={m}"]) for m in (10, 20, 40)])
    md.append("*Share of samples on digit positions (%)*\n\n" + table(["campaign", "uniform", "influence 10", "influence 20", "influence 40"], rows))

    sd = j("seeds/seeds.json")
    if sd:
        md.append("## Independent seeds (6.9B, seed 0 vs. seed 1, all 760)\n")
        rows = [[m, pct(r["auroc_seed_a"]), pct(r["auroc_seed_b"]),
                 f"{pct(r['disjoint_block_mean'])} ± {pct(r['disjoint_block_sd'])} ({r['disjoint_blocks']})",
                 pct(r["within_cache_sd"]), f"{r['spearman_scores_a_vs_b']:.2f}"] for m, r in sd["by_M"].items()]
        md.append(table(["M", "seed 0 (first M)", "seed 1 (first M)", "disjoint blocks, mean ± sd (n)",
                         "random-subset sd", "score Spearman"], rows))
        rows = [[m] + [f"{v:.3f}" for v in r.values()] for m, r in sd["policy_precision_vs_independent_seed"].items()]
        keys = list(next(iter(sd["policy_precision_vs_independent_seed"].values())))
        md.append("*Relative MSE of seed-0 policy scores against seed 1 at M=100 (eval; lower is better)*\n\n"
                  + table(["M_u"] + keys, rows))

    md.append("## Gray-box diagnostic and WikiMIA's temporal shift\n")
    rows = []
    names = ["WPMIA (black-box, kernel, M=100)", "Loss (gray-box)", "Min-K% 20%", "Min-K%++ 20%",
             "Exact contrast (LL_nm-LL_m)/LL_0", "Exact top-20 contrast"]
    for n in names:
        rows.append([n + " — eval"] + [pct(j(f"{c}/likelihood/likelihood.json")["eval"][n]["value"]) for c in camps])
    for label, get in (("Blind baseline: latest year in text, no-year texts at 2000 (no model) — all", lambda s: s["blind_latest_year"]["auroc"]),
                       ("WPMIA, all positions — all", lambda s: s["wpmia_all_positions"]),
                       ("WPMIA, digit positions removed — all", lambda s: s["wpmia_without_digit_positions"]["auroc"]),
                       ("WPMIA, digit positions only — texts with one", lambda s: s["wpmia_digit_positions_only"]["auroc"]),
                       ("Per-word contrast, first decile — all", lambda s: s["contrast_auroc_by_region"]["first_decile_all"]),
                       ("Per-word contrast, first decile without digits — all", lambda s: s["contrast_auroc_by_region"]["first_decile_no_digits"]),
                       ("Per-word contrast, rest without digits — all", lambda s: s["contrast_auroc_by_region"]["rest_no_digits"])):
        rows.append([label] + [pct(get(j(f"{c}/shift/shift.json")["all"])) for c in camps])
    s0 = j("p69b_s0/shift/shift.json")["all"]
    md.append(table(["Score (AUROC %)"] + list(camps.values()), rows) +
              f"\nNon-members mentioning a year ≥ 2022: {pct(s0['nonmembers_with_year_ge_2022'])}%; "
              f"members: {pct(s0['members_with_year_ge_2022'])}%.\n")

    rows = []
    for c in camps:
        k = j(f"{c}/costs.json")
        if k:
            cum = k["cumulative_seconds_per_text_condition"]
            rows.append([camps[c], f"{k['gpu_hours_total']:.2f}", f"{k['queries']:,}", f"{k['generated_tokens']:,}",
                         ", ".join(f"M={m}: {v:.2f}" for m, v in cum.items()), ", ".join(k["gpus"])])
    if rows:
        md.append("## Measured sampling cost (wall-clock GPU time, all 760 × 3 conditions)\n")
        md.append(table(["campaign", "GPU-h", "queries", "generated tokens", "cumulative s per (text, condition)", "GPU"], rows))
    md += post_hoc_sections(camps) + mimir_sections() + audit_sections()
    (R / "summary.md").write_text("\n".join(md))
    print(f"wrote {R / 'summary.md'}")


if __name__ == "__main__":
    main()
