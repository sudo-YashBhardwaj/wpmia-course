# WPMIA: findings

Numbers come from `results/summary.md`, which `python -m experiments.summary` generates
from the JSON outputs, unless another file is named. AUROC is in %, with 95% bootstrap CIs.
The figures are in `results/final/`. `NOTES.md` records decisions as they were made. Analyses
marked *post hoc* were designed after we saw earlier results.

## Summary

1. **Does WPMIA work as reported?** On WikiMIA-32 with Pythia-6.9B, yes.
   - WPMIA reaches 84.8 [81.9, 87.6], against 84.8 published.
   - All 14 Table 3 and Table 4 cells fall inside our CIs.
   - An independent seed gives 84.5 and Pythia-2.8B gives 85.2.
2. **How expensive does it need to be?** Less than the paper's budget curve suggests.
   - That curve is consistent with frequency-sorted truncation of an M = 100 cache.
   - Valid random subsets reach 80.2 at M = 20. Truncation gives 71.7, and the paper reports
     71.8.
   - M = 20 costs 4.7× less measured GPU time than M = 100.
3. **Can allocation improve efficiency?** On WikiMIA, modestly.
   - Influence-guided allocation adds +1.0 to +1.5 at M = 20 and 40.
   - It cuts estimation error by 23–28%.
   - It needs about 25–28% fewer queries at M = 20 when replaying cached samples.
4. **Membership or shortcut?** On WikiMIA-32, the signal is largely temporal (post hoc).
   - A date score that uses no model reaches 94.7.
   - WPMIA without digit-bearing positions falls to 60–63.
   - On texts that mention no year, it does no better than the unprefixed likelihood.
5. **Does it survive MIMIR?** We could not reproduce WPMIA on MIMIR.
   - With Pythia-2.8B-deduped it is at chance on both domains.
   - Loss and Min-K% match Table 16 on the same texts.
   - The frozen policy still reduces estimation error, but gives no AUROC gain.
   - **Verified (post hoc):** Table 16's Pythia-160M WPMIA values are the best of the authors'
     25 released τ/γ settings in every domain, all scored on the same evaluation records. At
     the stated setting (τ = 0.2, γ = 1), the authors' own released run averages 48.6, against
     71.1 published.
   - **Not established:** whether the same holds for the 2.8B values we compare against. Our
     data are consistent with it, but the authors released no 2.8B logs.

**Central question.** Influence-guided allocation improves estimation efficiency in every
setting we measured. We find no convincing evidence that its membership-inference gain
generalizes beyond WikiMIA's temporal confounding:
- it shrinks when digit positions are removed;
- it is inconclusive on date-free texts;
- it is absent on MIMIR.

## 1. Reproduction

- **Setting.** Pythia-6.9B in bf16 on WikiMIA length 32, with the authors' split: seed 42,
  7 + 7 prefix shots and 760 targets. We checked the split against their released per-target
  file. We use M = 100, top-k 20, MiniLM, τ = 0.2, ε = 1e-8 and γ = 1. We kept the authors'
  undocumented choices: top-k sampling, shots joined without a separator, NLTK word positions
  and summed log-likelihoods.
- **Table 3 (published → ours).**

  | Score | Published | Ours |
  |---|---|---|
  | LL | 58.8 | 58.2 |
  | +NP sequence | 75.5 | 74.5 |
  | +NP word | 52.0 | 51.7 |
  | +MP word | 51.4 | 50.1 |
  | WPMIA | 84.8 | 84.8 |
  | WPMIA, TPR@5%FPR | 27.9 | 28.2 |

  Table 4 (exact / cosine / kernel with both prefixes): published 81.0 / 79.8 / 84.8, ours
  81.7 / 80.4 / 84.8.
- **Agreement with the authors' independent M = 100 cache** (`results/p69b_s0/compare_authors.json`).
  Per-text log-likelihoods agree at r = 0.99, but the final per-text scores agree only at
  r = 0.87. Between our two seeds the score Spearman is 0.94. The AUROC reproduces more
  reliably than individual scores do.
- Figure 1 (`results/final/1_published_vs_reproduced.png`) shows these cells.

## 2. How many samples WPMIA needs (budget audit)

| | Evidence |
|---|---|
| **Verified in the released code** | The sampler stores each position's samples only as `Counter(...).most_common()` (`src/simmia/sampling/word_by_word.py:174`), so generation order is lost. With `--sample_count_limit M`, `_counter_first_words` (`src/simmia/postprocess/process_word.py:175-189`) walks that frequency-sorted list until it has used M samples. "Budget M" therefore means the M most frequent continuations of the M = 100 cache. The scripts behind Fig. 3b (`upstream/scripts/run_wikimia_pythia_parameter_ablation.sh:412-418, 320-321`) and Table 13 (`upstream/scripts_output_rebuttal/run_wpmia_wikimia_pythia_sampling_budget_stability.sh:457-458`, over five sampling-seed caches) pass the budget this way. |
| **Reproduced** | Our emulation of that truncation gives 68.7 / 71.7 / 77.3 / 82.7 at M = 10 / 20 / 40 / 70. Published Table 13 gives 68.3 / 71.8 / 78.3 / 83.2. Valid random M-subsets of the same cache give 76.1 / 80.2 / 82.8 / 84.1. The gap replicates with seed 1, and is smaller with Pythia-2.8B (79.8 vs. 75.5 at M = 20). |
| **Supported conclusion** | The published budget curves are consistent with frequency truncation, not with drawing M samples. They understate small-budget performance by up to 8 points. The paper's text describes drawing M samples. |
| **Uncertain** | Without the authors' run logs, we infer the commands behind the figure from the released scripts. The published Fig. 3b values we compare against are digitized from the figure (about ±0.5). Our caches are independent samples, not the authors'. |

- **Independent replicates.** Disjoint blocks of one cache are independent replicates.
  Their sd is 1.2 at M = 10 and 1.0 at M = 20. This matches the within-cache resampling sd
  and the paper's five-seed sd, so for M ≤ 40, resampling one cache is a fair uncertainty
  estimate.
- **Cost.** On an RTX 3090, measured sampling time per (text, condition) is 0.61 s at M = 20
  and 2.88 s at M = 100.
- Figure 2: `results/final/2_budget_truncation.png`.

## 3. Influence-guided adaptive allocation (our contribution)

**Method** (`wpmia/allocation.py`, `experiments/adaptive.py`).
- **Pilot.** We draw 2 samples for every (position, condition) unit.
- **Variance.** For the score S = (L_nm − γL_m)/L₀, the delta method gives
  Var(S) ≈ Σ (w_c / p̂)² σ²/n, with w = (−S, 1, −γ)/L₀.
- **Allocation.** The remaining budget goes to each unit in proportion to |w_c| σ / p̂
  (Neyman allocation). We shrink the pilot statistics, then use water-filling with exact
  budget control.
- **Estimate.** The final estimate uses only the fresh post-pilot samples.
- **Tuning.** We choose (m0, κ) on dev with a split-half criterion that uses no labels.
- **Controls.** Uniform sampling; random non-uniform allocation with equal counts; and
  allocation by variability only (∝ σ).

**Results** (eval set, equal query budgets, pilot included).

| Budget | Influence − uniform AUROC (6.9B s0 / s1 / 2.8B) |
|---|---|
| M = 10 | +0.1 / +0.3 / +0.2 (n.s.) |
| M = 20 | **+1.5 / +1.1 / +1.2** |
| M = 40 | **+1.4 / +1.0 / +1.1** |

- An independent bootstrap reproduces every CI to within 0.05 points. Influence beats uniform
  in 85–100% of sample orders at M = 20 and 40.
- Allocation by variability alone never helps (−0.2 to −1.5). Random non-uniform allocation
  costs 6–7 points. So *where* the samples go matters, and only the influence weights help.
- Against an independent seed, relative MSE falls from 0.317 to 0.228 at M = 20 and from
  0.182 to 0.137 at M = 40.

**Coverage vs. precision.** At equal budget, scoring every position beats scoring half of
them twice as often:
- a stratified half loses 2–6 points;
- the last half loses 9–17 points.

The signal is spread across the text (Figure 3).

**Cost.**
- **Queries.** Influence at M = 20 matches uniform sampling at M ≈ 27–28, so it needs about
  25–28% fewer queries. This is what an attacker billed per query would save. The figure
  comes from replaying cached samples.
- **Wall-clock.** Our local sampler pays a fixed cost per call (the forward pass over the
  context), and the two-stage policy pays it twice. A cost model fitted to measured stage
  timings gives these savings:
  - −26 to −35% (slower) at M = 10;
  - +2 to +9% at M = 20;
  - +21 to +27% at M = 40.

  This is a cost model, not a live adaptive run.

## 4. Temporal confounding in WikiMIA (post hoc)

- **The labels can be separated by date alone.**
  - No member mentions a year after 2016, while 311 of 380 non-members mention 2021 or
    later.
  - A date-only score that uses no model reaches 94.7, with undated texts placed at the
    median year (83.7 if placed at 2000).
  - The rule "mentions a year ≥ 2021" scores 90.9 and flags no member.
- **WPMIA tracks dates.**
  - Its Spearman correlation with the date score is 0.59.
  - Among non-members, it ranks undated texts above dated ones (AUROC 74.4).
  - Positions containing digits give 95.8–96.8 on their own; without them, WPMIA scores 60–63.
- **Dates enter through the prefix conditioning** (6.9B s0, all 760 texts).
  - The non-member prefix adds +16.3 with all positions, but only +6.0 [0.2, 11.8] without
    digit positions.
  - The member prefix adds +10.3 with all positions and +3.6 [−0.9, 8.1] without them.
  - With exact logits these become +21.3 vs. +4.9 and +7.5 vs. +5.9.
  - Removing positions from the score does not remove dates from the model's context, so
    these figures bound the effect rather than isolate it.
- **No cohort is both free of dates and large.**
  - Texts without a post-cutoff year (380 members, 69 non-members) can still be separated
    by date: date-only scores 70.9.
  - Texts with no year at all (52 + 52) give WPMIA 61.0 [49.4, 72.0], the unprefixed
    likelihood 65.0, and the exact contrast 62.6. This gives no evidence that the contrast
    adds anything there.
- **The allocation gain shrinks with the confound.**
  - Without digit positions: +0.2 to +0.4 at M = 20 (n.s.), and +0.7 to +0.8 at M = 40
    (significant on all three campaigns).
  - On texts with no year: −0.4 to +1.5, with CIs of about ±1.5.
  - The policy does not target dates: 8.0–8.5% of its samples land on digit positions,
    against 7.7% under uniform sampling.
- Figures 4 and 5: `results/final/4_allocation_gain.png`, `results/final/5_temporal_confounding.png`.

## 5. External validation on MIMIR

**Protocol.** We froze it (`NOTES.md`, `manifests/mimir.lock.json`) before any MIMIR
sampling.
- **Data and model.** Pythia-2.8B-deduped on MIMIR ngram_7_0.2, with the authors' split
  (seed 42, 10 + 10 shots).
- **Pools.** The shot, dev and eval pools are disjoint, with 250 + 250 eval texts per domain.
- **Settings.** M = 100, τ = 0.2, ε = 1e-8, γ = 1.
- **Policies.** The influence and variability policies are frozen from the WikiMIA
  Pythia-2.8B dev tuning (m0 = 2, κ = 8). No MIMIR label informed any choice.
- **Adaptation.** The paper's full 10-shot prefixes take 3,400–3,600 tokens, beyond Pythia's
  2,048 positions. We cut each shot to its first 100 words, using the authors' own
  `prefix_len` rule. Targets are never cut.
- Figure 6: `results/final/6_mimir.png`.

**Likelihood scores match Table 16; the prefix contrast does not** (eval set).

| | Wikipedia | PubMed Central | Table 16 (Wiki / PMC) |
|---|---|---|---|
| Loss | 68.6 [64.2, 73.1] | 79.7 [75.7, 83.4] | 66.2 / 77.8 |
| Min-K% 20% | 67.1 [62.7, 71.5] | 79.2 [75.2, 82.8] | 65.6 / 77.8 |
| Min-K%++ 20% | 65.0 [60.2, 69.6] | 67.0 [62.1, 71.5] | 64.2 / 66.0 |
| Black-box MC LL (averaged) | 68.5 [64.1, 72.8] | 77.7 [73.2, 82.0] | – |
| + non-member prefix (γ = 0), MC | 56.0 [50.8, 61.0] | 65.5 [61.0, 70.4] | – |
| **WPMIA (γ = 1), MC** | **46.8 [41.8, 51.8]** | **52.9 [47.9, 58.1]** | **65.7 / 77.9** |
| Exact contrast (γ = 1), gray-box | 46.0 [41.2, 50.7] | 52.5 [47.6, 57.7] | – |
| Date only (no model) | 47.6 [42.4, 52.9] | 51.1 [47.3, 55.1] | – |

- **The baselines behave as published.** Every gray-box baseline lands within 2.5 points of
  Table 16, and the black-box likelihood estimate works.
- **On PubMed, summing is a confound.** Members have more scored word positions than
  non-members (NLTK tokens, median 268 vs. 245, computed from the gated manifests). The
  authors' summed LL therefore scores 50.4, while the averaged one scores 77.7. The ratio
  scores are unaffected by summing.
- **The contrast itself is at chance, not only its estimate.** Exact logits give the same
  chance-level AUROC.
  - The member prefix cancels what the non-member prefix adds. Our descriptive γ sweep
    goes from 56.0 to 46.8 on Wikipedia and from 65.5 to 52.9 on PubMed.

**Possible explanations** (post hoc).
- **The two shot sets barely differ.** On MIMIR they shift a text's likelihood almost
  identically. The contrast numerator |L_nm − L_m| is 0.7% (Wikipedia) and 1.1% (PubMed) of
  |L_0|, against 5.2% on WikiMIA.
- **No temporal shift.** This is consistent with Section 4. On WikiMIA the member and
  non-member shots differ in time. MIMIR members and non-members do not: 2 of 1,000 texts
  mention a year ≥ 2021, and date-only scores 48–51.
- **Numerical fragility.** Two exact bf16 computations of the same tokens agree on LL to
  0.04 AUROC points. They agree on the per-text contrast only at Spearman 0.83–0.92, because
  rounding (median 1–2 nats) is a sizeable fraction of a numerator of 3.5–9.9 nats.

**Our deviations do not account for the gap to Table 16** (post hoc exact-logit diagnostic,
`results/mimir/diag.json`).
- **Configurations.** We crossed two models with two prefix lengths:
  - deduped and non-deduped Pythia-2.8B (the author scripts use the non-deduped model);
  - our 100-word shots, and the authors' full shots run past 2,048 positions, as their code
    does.
- **Result.** The exact contrast stays between 39.4 and 55.9 in all eight configurations, and
  LL does not change.

**Audit of Table 16's WPMIA values** (post hoc, 2026-12-07). Code: `experiments/mimir_audit.py`.
Outputs: `results/mimir/audit_160m.json` and `audit_2p8b.json`. Figure 7:
`results/final/7_mimir_160m_audit.png`.

*Verified.*
- **The authors' sweep scores every setting on the reporting set.**
  - `upstream/scripts/run_wpmia_mimir_tau_gamma_sweep.sh` reruns the scorer for τ ∈ {0.03,
    0.05, 0.1, 0.2, 0.5} × γ ∈ {0, 0.25, 0.5, 0.75, 1}.
  - It reads the cached records that the default run (`run_wpmia.sh`, τ = 0.2, γ = 1) writes.
    Both use `simmia_out/mimir/<split>/<model>/<domain>/10`.
  - The scorer evaluates every cached record (`src/simmia/run.py:152`). These are all texts
    except the 10 + 10 shots (`src/simmia/benchmark.py:133–144`).
  - The code has no validation or calibration option.
- **Every published 160M value is the sweep's best setting.**
  - In all seven domains, Table 16's Pythia-160M WPMIA value equals the highest of the 25
    released values for that domain (rank 1 of 25).
  - The seven-domain average of these maxima is 71.1, the paper's average.
- **At the stated setting, the authors' own run is near chance.**
  - The paper states τ = 0.2 for MIMIR "without additional tuning" (App. D) and "γ = 1.0 as the
    default contrast strength in all experiments" (Sec. 4.3).
  - At that setting the released 160M run averages 48.6 and is below 50 in five domains.
- **Four of the seven matching settings have γ = 0.** That drops the member-prefix contrast,
  which the paper's Fig. 5 (WikiMIA) calls the weakest variant.

*Consistent with the same explanation for 2.8B, but not established.* The authors released no
2.8B logs, so we cannot say which setting produced the 2.8B values.
- **Sampled estimates.** Ours show the same pattern (eval, descriptive):
  - at the stated setting, 46.8 (Wikipedia) and 52.9 (PubMed);
  - at the best of the same 25 settings, 56.4 and 69.2, both at τ = 0.5, γ = 0.
- **Exact logits.** γ = 1 never exceeds 55.9 in any of the eight configurations.
  - γ ≤ 0.5 reaches 68.9 (Wikipedia) and 79.9 (PubMed), the range of Table 16's 65.7 and 77.9.
  - The configuration closest to the author code (full shots, non-deduped model) gives 68.8 and
    77.4 at γ = 0.

*Not explained.* Our best sampled setting stays about 9 points below Table 16 in both domains.
- **Visible contributors.**
  - The 100-word shot cut: exact γ = 0 on Wikipedia gives 61.5 with cut shots and 68.6 with full
    shots (deduped model).
  - The sampled estimate falls below the exact one: on PubMed with cut shots, 69.2 vs. 79.9.
- **What would close it.** The authors' 2.8B caches or a GPU rerun with full shots.

Choosing the best of 25 settings per domain on the evaluation set biases AUROC upwards, so the
selected values overstate what any fixed setting achieves.

**Allocation on MIMIR** (eval set, frozen policy, equal budgets).
- **Influence − uniform AUROC.**
  - Wikipedia: +0.5 / +0.2 / −0.2 at M = 10 / 20 / 40.
  - PubMed: −1.1 [−1.9, −0.3] / −0.2 / +0.2.
- **Variability only.** 0.0 to +0.1 on Wikipedia, −0.4 to −0.8 on PubMed.
- **Estimation error.** Split-half error still falls by about 35% at M = 20: relative MSE
  goes from 2.38 to 1.53 (Wikipedia) and from 1.22 to 0.81 (PubMed). A relative MSE above 1
  means the estimation noise exceeds the spread of the score between texts.
  - The estimator improves as on WikiMIA, but the quantity it estimates shows no membership
    signal here.

**Prespecified filter check (13-gram/0.8, Wikipedia).**
- **Design.** We kept the same 250 eval members and drew the 250 non-members from the looser
  filter.
- **Result.** Every score is at chance:
  - Loss 49.9 [45.3, 54.6], Min-K%++ 53.4 [48.5, 58.0], WPMIA 51.0 [45.6, 56.5], exact
    contrast 43.9 [38.8, 49.1];
  - influence − uniform +0.8 / +0.3 / +0.3 (n.s.);
  - relative MSE from 1.78 to 1.16 at M = 20.
- **Interpretation.** With the members fixed, changing only the non-member filter moves Loss
  from 68.6 to 49.9. The 7-gram/0.2 signal of every method depends on how non-members were
  filtered, as Duan et al. (2024) report. MIMIR labels are proxies too.

**Cost.**
- Wikipedia: 35.5 M queries and 106 M generated tokens. PubMed: 41.9 M queries and 126 M
  tokens.
- Both domains together took 11.35 GPU-h on RTX 3090s, dev included.

## 6. Limitations

- **Imperfect labels.** WikiMIA labels are temporal proxies. MIMIR's 7-gram labels depend on
  the non-member filter. Nothing here supports detecting arbitrary private records, and
  nothing here concerns differential privacy.
- **Post hoc diagnostics.** The temporal analyses are post hoc, and they leave dates in the
  context. Removing digit positions and restricting to cohorts are diagnostics, not
  interventions. The date-free cohort is small (104 texts), and the prefix shots themselves
  contain dates.
- **Simulated allocation.** The adaptive results replay cached samples in a fresh random
  order. That order is a valid i.i.d. sequence, but the budgets and query savings are
  simulated. The wall-clock figures come from a cost model, not a live adaptive run.
- **Few independent seeds.** We have two independent sampling seeds for Pythia-6.9B and one
  for every other campaign. All other uncertainty comes from document bootstraps and from
  reordering one cache. Disjoint-block replicates support that approach for M ≤ 40.
- **Fidelity over preference.** We kept the authors' undocumented choices: top-k = 20, shots
  joined without a separator, and summed log-likelihoods.
- **MIMIR scope.**
  - We ran one model, one sampling seed and 250 pairs per domain.
  - We used 100-word shots, because the paper's full prefixes do not fit Pythia's context.
    Table 16 is therefore context for our results, not a like-for-like target.
  - For 160M, Table 16's WPMIA values are the best of the released τ/γ grid (Section 5). For
    2.8B, without the authors' logs, the gap is only partly explained.

## 7. Configurations and provenance

| Item | Value / file |
|---|---|
| Models (bf16) | pythia-6.9b @ `c0e3eee`, pythia-2.8b @ `2a259cd`, pythia-2.8b-deduped @ `7d977fe` (MIMIR) |
| Embeddings | all-MiniLM-L6-v2 @ `1110a24` |
| WikiMIA manifest | `manifests/wikimia32.json` (`wpmia/manifest.py`; dev 35 pairs, seed 20261204) |
| MIMIR manifests | `iamgroot42/mimir` @ `02500d3`; built by `wpmia/mimir.py`; selection and checksums in `manifests/*.lock.json` (texts are gated, not in git) |
| Sampler | `wpmia/sampler.py`; seeds 0 and 1. Tests check that greedy decoding equals `generate`, the sampling distributions and resuming. |
| Analyses | `experiments/*.py`, run by `experiments/run_all.sh` (WikiMIA) and `experiments/run_mimir.sh` (MIMIR). Post hoc: `shift`, `confounding`, `adaptive_check`, `exact_contrast`, `external_diag`, `contrast_numerics`, `mimir_audit` |
| Results | `results/<campaign>/…/*.json`, `results/summary.md`, `results/final/*.png` |
| Compute | All on RTX 3090s. Measured from the timings stored in the caches: WikiMIA 1.83 + 1.86 GPU-h (6.9B) and 0.90 GPU-h (2.8B); MIMIR 11.35 GPU-h for both domains and 2.44 GPU-h of new sampling for the filter check. Estimated from job timestamps: about 0.8 GPU-h for the exact-logit diagnostic. |
