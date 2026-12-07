# WPMIA lab notes

A running record of decisions, measurements and findings, kept during the work (times are
local, 2026-12-04/05). `results/summary.md` is the reference for every number; `FINDINGS.md`
is the synthesis. Newest entries go at the end of each section.

## Decisions

- **Split.**
  - We use the authors' exact WikiMIA-32 split: seed 42, 7+7 prefix shots, 380 zipped
    pairs. We verified it: our 760 targets equal the target set in their released
    mechanism CSV, whose rows are our order rotated by 6.
  - On top of that: 35 pairs (70 examples) form `dev`, drawn with seed 20261204; the other
    690 form `eval`.
  - P0 numbers are reported on all 760 (paper protocol) and on `eval`.
- **Sampler** (`wpmia/sampler.py`). It reproduces `word_by_word_hf` exactly:
  - same contexts (`prefix + "".join(words[:k])`), tokenized per context;
  - top-k = 20, temperature 1, 3 new tokens, eos padding;
  - shots joined with no separator.

  It is faster because all positions share one full-sequence forward pass, and the
  continuations run as a masked tree on the KV cache. Tests check:
  - greedy decoding equals `generate` token for token;
  - first- and second-token frequencies match the top-20 distribution;
  - per-round seeds;
  - resume/extend, and refusal to mix configurations.

  104 of 26,677 contexts (0.4%) tokenize differently from the full sequence; they get
  their own extra tokens.
- **Storage.**
  - Samples are stored in generation order in rounds of 10, each with its own seed:
    one `.npz` per (example, condition), written atomically.
  - The stored config (model commit, dtype, top_k, round size, seed, content hash) must
    match or the sampler refuses to extend. This fixes the author cache-key collision.
- **Scoring** (`wpmia/scoring.py`). It reproduces `_wpmia_record_log_likelihoods` and
  `--sample_count_limit` truncation exactly; tests compare with the author code.
- **Experiment B.**
  - Policy hyperparameters are m0 ∈ {2,3,5} and κ ∈ {0,2,8}, chosen on dev with a
    label-free split-half precision criterion.
  - The final estimate uses only fresh post-pilot samples. A pooled variant is reported
    as a diagnostic.
- **Model pins.**
  - pythia-6.9b @ `c0e3eee36dc47af0c49f361c74cfe459c09f7f23`
  - pythia-2.8b @ `2a259cdd96a4beb1cdf467512e3904197345f6a9`
  - pythia-2.8b-deduped @ `7d977fed8c4ce9649816af8cd5fe36a639cbe5b2` (MIMIR)
  - MiniLM @ `1110a243fdf4706b3f48f1d95db1a4f5529b4d41`
- **Environment.** torch 2.15.0, transformers 4.57.6, Python 3.12, identical on the analysis
  machine and the GPU machines (`requirements.txt`, `requirements-gpu.txt`).

## Prespecified analyses (written 22:45, before any eval result)

- **P0.** Fixed paper settings (τ=0.2, γ=1, ε=1e-8, M=100), reported on all 760 and on
  eval (690):
  - WPMIA AUROC vs. the published 84.8;
  - Table 3 rows, with sum and mean aggregation;
  - Table 4 cells.
- **Fig. 3b.** AUROC vs. M ∈ {5,10,20,40,70,100}: random M-subsets (20 repeats) vs. the
  author truncation. Primary contrast: the gap between the two curves.
- **Experiment A.** Equal budget b ∈ {5,10,20}; designs: all, ½ stratified, ½ suffix,
  ¼ stratified, ¼ suffix. Primary: each design vs. all positions at the same b
  (paired document bootstrap, 20 repeats).
- **Experiment B.**
  - Budgets M_u ∈ {10,20,40}; policies: uniform, random, variability, influence.
  - (m0, κ) chosen on dev by split-half precision only.
  - Primary: influence vs. uniform on eval (AUROC and TPR@5%FPR), plus relative MSE
    against the independent seed.
- **Confirmation.** Seed 1 (all 760) and Pythia-2.8B: rerun the same scripts unchanged.
- **Gray-box diagnostic.** Loss, Min-K%, Min-K%++ and exact-logit contrast vs. WPMIA, on
  the same texts.

## Audit of author code (status)

| Item | Finding | Kind |
|---|---|---|
| Fig. 3b / Table 13 budgets | `--sample_count_limit` keeps the most frequent continuations of the M=100 cache, not a random M-subset. Provenance: `upstream/scripts/run_wikimia_pythia_parameter_ablation.sh:412-418,320-321` (Fig. 3b) and `upstream/scripts_output_rebuttal/run_wpmia_wikimia_pythia_sampling_budget_stability.sh:457-458` (Table 13) | genuine methodological flaw; quantified in P0 |
| SimMIA* smoothing | a sampled label gets the Laplace +1 twice (`process_word.py` `_process_label_word_data`) | minor quirk; reproduced as-is |
| Cache key | `{out}/{data}/{sub}/{model}/{shots}` ignores num_samples, top_k and seed | genuine bug (silent reuse); avoided by our per-file config |
| Prefix | shots joined with `""`; target text glued to the prefix | undocumented choice; kept |
| Sum vs. mean | log-likelihoods are summed | rank-equivalent for the ratio scores; changes LL and word-level rows (Table 3); both reported |
| top-k = 20 | sampling distribution truncated, not stated in the paper | undocumented choice; kept |
| Word positions | NLTK tokens with whitespace attached; first word never scored; punctuation positions scored | undocumented; kept |
| Resume | appends JSON lines non-atomically; a truncated last line breaks reload | genuine bug; our writes are atomic |
| Released sweeps (`upstream/logs/wpmia/`) | WikiMIA (Table 1) matches τ=0.2, γ=1. WikiMIA-25: Pythia-6.9B (89.0) and Qwen3-8B (65.9) match τ=0.2, γ=1, although Table 10 states τ=0.1; Claude-Haiku (66.3) matches τ=0.03, γ=0.9, the best of 64 completed grid points on the evaluation set; GPT-5's 91.0 is not among the 41 completed GPT-5 points (max 85.6). MIMIR, Pythia-160M: every Table 16 WPMIA value is the best of the domain's 25 τ/γ points (τ=0.2, γ=1 averages 48.6 vs. 71.1; see 2026-12-07). No script for Table 11 (81.25 at M=20, vs. about 72 in Table 13) | provenance questions; outside our experiments |

## Sampling runs

Each campaign was split into 6 example shards, run as independent single-GPU jobs (RTX 3090,
bf16) with a 2-hour limit and resumed from the per-file caches. Measured costs are in
`results/*/costs.json`.

- **Shards are single-label.** The sampler's `[shard::6]` over the interleaved
  (non-member, member) order puts only non-members in shards 0/2/4 and only members in
  1/3/5. The samples are unaffected: per-text seeds, and identical RTX 3090s and software
  for every shard. But partial analyses need complementary shards (0+1 form complete
  pairs). A future sharding should stride by pair. (The MIMIR manifests store examples in
  random order for this reason.)

## Results

- **Validation, 22:40.** First 49 targets, our seed 1 at M=20 vs. the authors' released
  per-target values (M=100):
  - Pearson r = 0.98 (L0), 0.97 (Lnm), 0.97 (Lm).
  - Ours are 1–2 nats lower on average, as expected: E[log p-hat] < log p, and the gap is
    larger at small M.
  - The WPMIA ratio itself agrees at r = 0.72 (M=20, noisier).
  - The samples are sensible continuations.
  - Throughput on an RTX 3090: 0.6 s per (text, condition) at M=20, peak 14 GiB. A
    6.9B shard of 127 texts reaches M=100 in about 18 min.

### Pythia-6.9B, seed 0, M=100 (`results/p69b_s0/`, complete 23:18)

- **P0, all 760.** All published cells are reproduced within about 1.3 points; nothing
  was tuned.
  - WPMIA AUROC 84.8 [81.9, 87.6], TPR@5% 28.2 (paper: 84.8 / 27.9).
  - Table 3:

    | Score | Ours | Paper |
    |---|---|---|
    | LL | 58.2 | 58.8 |
    | +NP seq | 74.5 | 75.5 |
    | +NP word | 51.7 | 52.0 |
    | +MP word | 50.1 | 51.4 |

    Sum vs. mean aggregation changes LL by at most 0.3.
  - Table 4: exact 59.5 / 72.9 / 81.7; cosine 57.7 / 71.4 / 80.4; kernel 58.2 / 74.5 / 84.8.
  - SimMIA 71.9 (71.4). SimMIA* 79.4 (82.8).
  - Eval only (690): WPMIA 84.2 [81.1, 87.2].
  - Against the authors' cache: per-text L0/Lnm/Lm r = 0.99, but the WPMIA score only
    r = 0.87 between two independent M=100 runs.
- **Fig. 3b, all 760.**

  | M | Random M-subsets | Our author-truncation emulation | Published Table 13 |
  |---|---|---|---|
  | 5 | 71.8 | 68.3 | – |
  | 10 | 76.1 | 68.7 | 68.3 |
  | 20 | 80.2 | 71.7 | 71.8 |
  | 40 | 82.8 | 77.3 | 78.3 |
  | 70 | 84.1 | 82.7 | 83.2 |
  | 100 | 84.8 | 84.8 | 84.5 |

  The published budget curve is an artifact of truncation. Valid subsampling reaches 80
  at M=20, 5× fewer queries than M=100.
- **Experiment A, eval.** Coverage beats precision. At equal budget, every
  fewer-positions design loses:
  - ½ stratified: −2.9 / −4.0 / −5.7 at b = 5 / 10 / 20;
  - ½ suffix: −10 to −13;
  - ¼ designs: worse still.

  The per-word evidence decays along the text: decile AUROCs are 74.6, 61.8, 62.2, 61.6,
  56.2, 56.9, 58.9, 58.5, 56.7, 51.8. The prefix effect is strongest early.

  *Exploratory (post hoc, from eval):* the first-½ positions with double M give +2.2
  [0.5, 4.0] at b=5, +1.7 at b=10 and −0.3 at b=20. It replicates on seed 1 and 2.8B,
  but it is mostly dates; see the temporal-shift entry.
- **Experiment B, eval, 20 reorderings.** (m0, κ) = (2, 2) were chosen on dev without
  labels.

  | Budget M_u | Influence − uniform | Pilot pooled |
  |---|---|---|
  | 10 | +0.1 [−0.4, 0.6] | +1.6 |
  | 20 | **+1.5 [1.1, 1.9]** | +1.8 |
  | 40 | **+1.4 [1.1, 1.7]** | +1.5 |

  - Variability-only: −0.2 to −1.1. Random non-uniform: −6 to −7.
  - Split-half relative MSE: 0.585 → 0.459 at M_u=10 and 0.361 → 0.275 at M_u=20.
  - Influence at M_u=40 (83.4) ≈ uniform at M≈60; at M_u=20 (80.7) ≈ uniform at M≈25.
- **Gray-box, eval.**
  - Loss 62.9, Min-K% 64.9, Min-K%++ 69.2.
  - Exact-logit contrast 91.7 [89.4, 93.9]; the same over the top-20 distribution 86.1;
    WPMIA 84.2.
  - MC exact-match p vs. exact top-20 word probability: Spearman 0.97, means 0.433 vs. 0.431.
  - So WPMIA estimates a contrastive likelihood under top-k=20 sampling well; the top-k
    truncation itself costs about 5.6 AUROC points.

### Pythia-2.8B, seed 0, M=100 (`results/p28b_s0/`, complete 23:33, 0.90 GPU-h)

The scripts were run unchanged; (m0, κ) were re-chosen on dev by the same rule. No
published 2.8B numbers exist for this setting.

- **P0, all 760.**
  - WPMIA 85.2 [82.6, 87.8], TPR@5% 38.2. Eval: 84.5 [81.6, 87.5].
  - Table 3: LL 57.7, NP_seq 77.4, NP_word 55.2, MP_word 54.7.
  - Table 4: exact 57.9 / 79.0 / 85.0; cosine 58.0 / 73.7 / 79.5; kernel 57.7 / 77.4 / 85.2.
  - SimMIA 74.2, SimMIA* 83.4.
  - Component ordering as for 6.9B. τ = 0.1 would give 87.6; not tuned, report only.
- **Fig. 3b.** Random subsets vs. truncation:

  | M | Random subsets | Truncation |
  |---|---|---|
  | 5 | 71.3 | 70.8 |
  | 10 | 75.9 | 72.9 |
  | 20 | 79.8 | 75.5 |
  | 40 | 82.9 | 81.6 |
  | 70 | 84.5 | 83.4 |
  | 100 | 85.2 | 85.2 |

  The truncation penalty is the same in sign but smaller than for 6.9B: 4.3 vs. 8.5
  points at M=20.
- **Experiment A, eval.** Replicates.
  - ½ stratified −3.2 / −3.8 / −5.7; ½ suffix −13 / −14 / −17 (b = 5 / 10 / 20).
  - Decile evidence: 76.3, 62.1, 64.0, 60.8, 55.2, 61.5, 52.0, 56.7, 54.8, 51.3.
  - *Exploratory first-½ design* (post hoc, chosen on 6.9B eval; same texts, different
    model and samples): +4.1 [2.1, 6.1] at b=5, +3.6 [1.5, 5.6] at b=10,
    +1.4 [−0.7, 3.6] at b=20.
- **Experiment B, eval.** Replicates; dev chose (m0, κ) = (2, 8).

  | M_u | Influence − uniform | Pooled |
  |---|---|---|
  | 10 | +0.2 [−0.2, 0.7] | +1.6 [1.2, 2.0] |
  | 20 | **+1.2 [0.8, 1.6]** | +1.6 |
  | 40 | **+1.1 [0.9, 1.4]** | +1.3 |

  - Variability-only: −1.4 / −0.7 / −0.3. Random: −6.6 to −6.9.
  - Split-half relative MSE: 0.740 → 0.579 (M_u=10) and 0.449 → 0.345 (M_u=20).
- **Gray-box, eval.**
  - Loss 61.0, Min-K% 60.9, Min-K%++ 63.5.
  - Exact contrast 94.5 [92.9, 96.1]; top-20 contrast 85.7; WPMIA 84.5.
  - The top-k truncation costs about 9 points here.
- **Machine check (6.9B s0).** Agreement with the authors' cache, separately for the
  three machines that ran this campaign: r = 0.991–0.994 (L0), 0.989–0.992 (Lnm),
  0.990–0.992 (Lm); mean differences ≤ 0.16 nat. One machine had logged old GPU (Xid)
  errors from an earlier job; its outputs show no trace.
- **Ops.** One shard's job hit its 2-hour limit seconds after printing `shard 4/6
  complete`, so the job logged exit 0 without the worker's final line. Its files are
  complete and config-checked.

### Pythia-6.9B, seed 1 (`results/p69b_s1/`) and seed comparison (`results/seeds/`)

Same scripts, unchanged; dev chose (m0, κ) = (2, 8).

- **P0, all 760.**
  - WPMIA 84.5.
  - Table 3: LL 58.2, NP_seq 74.2, NP_word 55.0, MP_word 53.1. The word-level rows sit
    near chance and move by about 3 points between seeds.
  - Table 4 kernel 58.2 / 74.2 / 84.5. SimMIA 71.4, SimMIA* 79.5.
  - Against the authors' cache: WPMIA score r = 0.87 (seed 0: 0.87).
- **Fig. 3b, M=20:** random 79.9 vs. truncation 71.9.
- **Experiment A, eval.**
  - ½ stratified −2.0 / −4.0 / −6.1; ½ suffix −8.9 / −11.8 / −13.3.
  - Exploratory first-½: +4.2 [2.4, 5.9] / +1.8 [0.1, 3.6] / +0.3 [−1.5, 2.1].
- **Experiment B, eval.**

  | M_u | Influence − uniform | Pooled | Variability | Random |
  |---|---|---|---|---|
  | 10 | +0.3 [−0.2, 0.7] | +1.6 | −1.5 | −6.3 |
  | 20 | **+1.1 [0.8, 1.4]** | +1.4 | −0.7 | −6.4 |
  | 40 | **+1.0 [0.7, 1.2]** | +1.1 | −0.2 | −5.9 |

- **Seeds 0 vs. 1, all 760.**

  | M | Seed 0 | Seed 1 | Disjoint-block replicates, both seeds | Random-subset sd | Score Spearman |
  |---|---|---|---|---|---|
  | 5 | 72.1 | 69.9 | 72.0 ± 1.5 (40 blocks) | 1.6 | 0.45 |
  | 10 | 76.4 | 73.1 | 76.3 ± 1.2 (20) | 1.4 | 0.58 |
  | 20 | 80.2 | 77.7 | 79.9 ± 1.0 (10) | 0.9 | 0.74 |
  | 40 | 81.9 | 81.8 | 82.3 ± 0.5 (4) | 0.7 | 0.85 |
  | 70 | 84.1 | 83.4 | – | 0.3 | 0.91 |
  | 100 | 84.8 | 84.5 | – | – | 0.94 |

  - Seed and block AUROCs use the first M samples. Rounds are independently seeded, so
    disjoint blocks are true independent replicates.
  - For M ≤ 40 their sd matches the random-subset sd from one cache. Within-cache
    resampling is therefore an honest proxy there, and it is the same size as the paper's
    5-seed Table 13 sd.
  - Seed 1's early rounds sit about 2 sd low by chance.
  - Per-text scores are much less reliable than the AUROC: Spearman 0.74 at M=20.
- **Policy precision against the independent seed** (eval; reference: seed 1 at M=100;
  policies run on seed 0):

  | M_u | Uniform | Influence | Pooled | Variability | Random |
  |---|---|---|---|---|---|
  | 10 | 0.555 | 0.426 | 0.384 | 0.675 | 1.207 |
  | 20 | 0.317 | 0.228 | 0.217 | 0.357 | 0.828 |
  | 40 | 0.182 | 0.137 | 0.132 | 0.197 | 0.570 |

  Influence cuts the MSE by 23–28% at every budget. This confirms the split-half
  criterion used for tuning.

### WikiMIA temporal shift (`experiments/shift.py`, `results/*/shift/`; added after the A/B results)

This is not prespecified. It started from the first-decile evidence and is reported as a
diagnostic.

- **Labels are separable by date alone.** 81.6% of non-members mention a year ≥ 2022;
  0% of members do. A blind baseline (minus the latest year in the text, no model)
  reaches AUROC **83.7**, vs. WPMIA 84.8.
- **WPMIA's signal sits on digit-bearing positions** (7.7% of positions; same pattern on
  all three campaigns):

  | | 6.9B s0 | 6.9B s1 | 2.8B |
  |---|---|---|---|
  | Digit positions only | 95.8 | 96.8 | 96.8 |
  | Digit positions removed | 63.3 | 62.8 | 60.4 |

  The first-decile advantage disappears without digits: 58.1 vs. 61.4 for the rest
  (6.9B s0). Eval deciles without digits: 56.7, 58.4, 54.8, 54.7, 50.4, 52.2, 54.9, 53.9,
  51.7, 50.7. The prefix shots prime year tokens: member shots predict old years,
  non-member shots 2022–23. On WikiMIA-32 this is mostly temporal-shift detection, not
  evidence of memorization.
- **The query-efficiency results survive in direction, but are smaller.** Digit positions
  removed, eval, same dev-chosen settings:
  - influence − uniform: +0.3 / +0.4 / +0.8 (6.9B s0), +0.2 / +0.4 / +0.7 (s1),
    −0.2 / +0.2 / +0.8 (2.8B) at M_u = 10 / 20 / 40;
  - significant at 40 everywhere; random still −1 to −3; variability still ≤ 0;
  - Experiment A: suffix still loses (−2 to −5); stratified ½ −0.2 to −1.9;
  - the exploratory first-½ design is no longer clearly positive (+0.2 to +2.4, CIs
    include 0).
- **The influence policy does not exploit the shortcut.** It puts 8.0–8.5% of
  post-pilot samples on digit positions vs. 7.7% uniform, so its gain is variance
  reduction (−23–28% MSE against the independent seed), not date targeting.

### Answer to the central question (state on 2026-12-05, 00:30, before MIMIR; see `FINDINGS.md`)

Can WPMIA reach comparable or better performance with fewer queries by allocating its
budget better? **Yes, modestly, on WikiMIA-32**, with the caveat above about what is
being detected.

1. **The largest "saving" is a correction, not a new method.** The paper's budget curve
   (Fig. 3b / Table 13) comes from truncating to the most frequent continuations. Valid
   uniform subsampling at M=20 gives 79.8–80.2 AUROC, against 71.7–75.5 under truncation,
   on all three campaigns. The measured GPU time is 0.61 s vs. 2.88 s per
   (text, condition) for M=20 vs. M=100 on a 3090: 4.7× less.
2. **Coverage beats precision.** At equal budget, querying every position at lower M
   beats querying half or a quarter of them at higher M. Contiguous suffixes are much
   worse (−9 to −17).
3. **Variance-and-influence (Neyman) allocation after a 2-sample pilot gains AUROC at
   equal budget:**
   - +1.1 to +1.5 at M_u = 20 and 40, on 2 models × 2 seeds (+0.1–0.3 at M_u=10);
   - estimator MSE −23 to −28% against an independent seed;
   - influence at M_u=20 matches uniform at M ≈ 27–28, about 27% fewer queries;
   - variability-only allocation does not help, and random non-uniform allocation hurts
     badly (−6 to −7).

   These are simulated query counts on cached samples, not measured wall-clock.
4. **On WikiMIA-32 most of the discrimination comes from year tokens** (blind baseline
   83.7). Without digit positions, WPMIA falls to 60–63, and the allocation gain shrinks
   to +0.7–0.8 at M_u=40. The paper's absolute AUROCs should not be read as evidence of
   reliable membership detection.

## MIMIR external validation: protocol frozen 2026-12-05 00:30, before any MIMIR sampling

Question: does influence-guided allocation still beat uniform allocation on a benchmark
without WikiMIA's temporal shortcut?

- **Data.** MIMIR (`iamgroot42/mimir` @ `02500d3`), split `ngram_7_0.2` (the paper's
  Table 16 setting), domains `wikipedia_(en)` and `pubmed_central`.
  - Members are `train/` (Pile train), non-members `test/` (Pile test). The loading script
    zips the two files, so PubMed has 491 pairs.
  - Split exactly as `simmia.benchmark.process_data`: seed 42, 10 + 10 shots
    (`tests/test_mimir.py` checks this against the author code).
  - Then 20 dev pairs and 250 eval pairs (500 texts) per domain, seed 20261205.
  - `wpmia/mimir.py` builds the manifests. They contain gated text and stay out of git;
    `manifests/mimir.lock.json` holds the line indices and checksums.
- **Reduced-length protocol (necessary, not optional).**
  - Ten full shots plus a target reach 3,590 (Wikipedia) / 3,469 (PubMed) tokens, beyond
    Pythia's 2,048 positions. The author code does not truncate, so the published Table 16
    setting runs past the trained context.
  - We keep T = 10 and cut each shot to its first **100 words** with the authors'
    `--prefix_len` rule, chosen as the largest multiple of 10 that fits.
  - Longest contexts: 2,036 / 1,903 tokens. Targets are never cut.
- **Model and sampling.**
  - `EleutherAI/pythia-2.8b-deduped` @ `7d977fe`, bf16. The paper says the Pythia-dedup
    family; the authors' `upstream/scripts/run_paper_sampling_cache_queue.sh` uses the non-deduped models.
  - Same sampler and settings as WikiMIA: M = 100 (stages 20 / 40 / 70 / 100), top-k 20,
    temperature 1, 3 tokens, seed 0; MiniLM, τ = 0.2, ε = 1e-8, γ = 1.
- **Methods.**
  - Uniform WPMIA at M = 10 / 20 / 40 / 100.
  - Influence (m0 = 2, κ = 8) and variability (m0 = 2, κ = 8), **frozen from the WikiMIA
    Pythia-2.8B dev tuning** (seed 1 of 6.9B chose the same); no MIMIR tuning.
  - Random non-uniform allocation as a control.
  - Gray-box references: Loss, Min-K% 20%, Min-K%++ 20%, exact-logit contrast.
  - Negative control: the date-only baseline (minus the latest year in the text).
- **Primary comparison.**
  - Influence − uniform AUROC at M_u = 20 and 40, per domain, on eval.
  - 20 random sample orders; paired bootstrap over (non-member, member) pairs.
  - Pairs are arbitrary zips of the shuffled lists; the texts are independent.
- **Secondary.** M_u = 10; TPR@5%FPR; split-half relative MSE (M_u ≤ 25); queries,
  generated tokens, measured GPU time.
- **Reduced-size fallback.** Only if the pilot throughput makes 500 texts per domain
  infeasible: keep the eval pairs with the lowest random `rank`, decided before any eval
  result.
- **Secondary filter check** (only if the primary finishes comfortably):
  - Wikipedia, `ngram_13_0.8`, with the same prefixes and the same eval members.
  - 250 non-members drawn at random from the 13_0.8 test file, excluding texts in the
    7_0.2 file.
  - Same frozen policies.
- 01:00: the filter-check manifest (`mimir-wiki13`, 250 non-members from 925 candidates
  not in the 7_0.2 file) was built and frozen with
  `python -m wpmia.mimir --filter-check-from …`. Its eval members are the 250 `mimir-wiki7`
  eval members.
- MIMIR pilot (dev texts, RTX 3090): M=20 stage 1.9–2.7 s per (text, condition) for about
  225 positions, peak 8.8 GiB. That projects to about 11 GPU-h for both domains, so the
  full 500 texts per domain are kept; no reduced-size fallback.

### Post hoc WikiMIA diagnostics, 2026-12-05 (`results/*/confounding/`, `results/adaptive_check.json`)

- **Years by class (all 760).**

  | Latest year | Members | Non-members |
  |---|---|---|
  | none | 52 | 52 |
  | < 2000 | 2 | 11 |
  | 2000–2016 | 326 | 4 |
  | 2017–2020 | 0 | 2 |
  | 2021 | 0 | 1 |
  | 2022 | 0 | 31 |
  | 2023 | 0 | 275 |
  | ≥ 2024 | 0 | 4 |

  No member mentions a year after 2016.
- **Date-only baseline.** Orientation checked: reversed it gives 5.3. Its strength depends
  on how texts without a year are placed (both choices are label-free):

  | Variant | AUROC | TPR@5% |
  |---|---|---|
  | Minus latest year, no-year texts at the median year | **94.7** | 82.4 |
  | Same, no-year texts at 2000 (as in `shift.py`) | 83.7 | – |
  | Rule "mentions a year ≥ 2021" | 90.9 | – |

  The rule flags 311/380 non-members and 0 members.
- **Agreement with WPMIA (6.9B s0).**
  - Spearman 0.59 overall; 0.12 within members, 0.23 within non-members.
  - Decision agreement 77% (κ = 0.53).
  - Among non-members, WPMIA ranks undated above dated texts: AUROC 0.74.
- **Cohort "no year ≥ 2021"** (380 members, 69 non-members). It is still
  date-confounded: the date-only score is 70.9 there.

  | | 6.9B s0 | 6.9B s1 | 2.8B |
  |---|---|---|---|
  | WPMIA | 71.5 [64.1, 78.3] | 70.2 | 75.8 |
  | Unprefixed LL | 72.4 | 72.6 | 71.6 |
  | NP_seq | 56 | 56 | 57 |
  | WPMIA, digits removed | 55 | 55 | 58 |
- **Cohort "no year at all"** (52 + 52; date-only = 50 by construction).

  | | 6.9B s0 | 6.9B s1 | 2.8B |
  |---|---|---|---|
  | WPMIA | 61.0 [49.4, 72.0] | 60.9 | 56.8 |
  | LL | 65.0 [53.8, 76.3] | 64.7 | 65.1 |
  | Exact contrast | 62.6 [51.1, 73.3] | – | – |
  | NP_seq | 52 | 49 | 51 |
- **Adaptive gain within cohorts** (eval, frozen settings; influence − uniform):
  - no year ≥ 2021 (n = 406, 61 non-members): M_u = 20: +0.7 / +1.3 / +0.6;
    M_u = 40: +0.5 / +0.6 / +1.0;
  - no year at all (about 94 texts): M_u = 20: +0.8 / −0.4 / −0.3; M_u = 40: +1.5 / 0.0 / +0.9.
  - All CIs are about ±1 to ±1.5.
- **Prefix conditioning (6.9B s0, all 760).** The large gains from the non-member prefix,
  and much of the member-prefix gain, sit on digit-bearing positions. The model still
  sees the dates in its context.

  | Score source | Positions | LL → NP_seq → WPMIA | NP − LL | WPMIA − NP |
  |---|---|---|---|---|
  | MC | all | 58.2 → 74.5 → 84.8 | +16.3 | +10.3 |
  | MC | digits removed | 53.7 → 59.7 → 63.3 | +6.0 [0.2, 11.8] | +3.6 [−0.9, 8.1] |
  | Exact logits | all | 63.3 → 84.6 → 92.1 | – | – |
  | Exact logits | digits removed | 54.3 → 59.3 → 65.1 | +4.9 [−1.0, 11.1] | +5.9 [1.5, 9.8] |
- **Adaptive CIs re-derived.** An independent bootstrap (seed 12345, 2,000 resamples)
  matches the stored CIs within 0.05. Influence beats uniform in 85–100% of sample orders
  at M_u = 20 and 40, and 45–65% at 10.
- **Wall-clock cost model.** Measured stage timings fit t = a + b·samples per call within
  1 ms: a = 0.14 s and b = 23 ms (6.9B); a = 0.06 s and b = 12 ms (2.8B). The two-call
  adaptive policy vs. uniform at the matched budget:

  | M_u | Query saving | Wall-clock saving |
  |---|---|---|
  | 10 | 4–14% | −26 to −35% (slower) |
  | 20 | 25–28% | +2 to +9% |
  | 40 | 33–38% | +21 to +27% |

  This is a model from measured timings, not a live adaptive run. A per-query billed
  (API) setting would realize the query saving.
- **02:10, surprise on MIMIR Wikipedia.** WPMIA is at chance (eval 46.8 [41.8, 51.8]; the
  paper reports 65.7). Loss is 68.6 [64.2, 73.1] (paper 66.2) and the exact contrast 46.0.
  The labels and the estimator are fine; the contrast itself fails.
- *Post hoc diagnostic added*, to explain the gap to Table 16 and not to tune anything:
  exact-logit LL, NP_seq and contrast under {deduped, non-deduped} × {100-word shots, full
  shots beyond 2,048 tokens as in the author code}. Forward passes only, no sampling
  (`experiments/exact_contrast.py`).
- **03:20, MIMIR primary results** (eval, 250 + 250 per domain; 11.35 GPU-h: 5.11 Wikipedia + 6.24 PubMed,
  including dev, RTX 3090s).
  - Gray-box baselines reproduce Table 16, so the data, model and labels are sound.
    - PubMed: Loss 79.7 (paper 77.8), Min-K% 79.2 (77.8), Min-K%++ 67.0 (66.0).
    - Wikipedia: Loss 68.6 (66.2), Min-K% 67.1 (65.6), Min-K%++ 65.0 (64.2).
  - WPMIA is at chance on both domains: Wikipedia 46.8 [41.8, 51.8], PubMed 52.9
    [47.9, 58.1]; paper 65.7 / 77.9. The exact-logit contrast is also at chance (46.0 /
    52.5), so this is not MC noise: the prefix contrast carries no membership signal here.
  - The non-member prefix alone (NP_seq) is close to Loss on PubMed (exact 79.6) and lower
    on Wikipedia (61.5). With γ = 1 the member-prefix term cancels it. Wikipedia γ sweep: 0 → 56.0,
    1 → 46.8.
  - The prefixes barely move the per-position estimates: mean ℓ on Wikipedia is −1.508
    (none), −1.514 (non-member prefix), −1.517 (member prefix). On WikiMIA they move a lot.
  - Frozen policies: no AUROC gain at any budget. Influence Δ: Wikipedia +0.5 / +0.2 / −0.2,
    PubMed −1.1 / −0.2 / +0.2 at M_u = 10 / 20 / 40 (CIs about ±0.8).
  - Split-half error still drops by about 35%: relative MSE 2.38 → 1.53 (Wikipedia) and
    1.22 → 0.81 (PubMed) at M = 20. The estimator improves; there is just no signal to
    recover. Relative MSE > 1 means estimation noise exceeds the between-text spread of the
    score.
  - Machine check: per-condition mean ℓ does not differ by machine (Kruskal–Wallis p ≥ 0.19
    on both domains); per-machine LL AUROCs agree within noise.
- **03:25, PubMed length confound in summed LL.** Members have more scored word positions
  (NLTK tokens: median 268 vs. 245; MIMIR caps whitespace words at 200, so those are equal);
  minus the position count alone scores AUROC 26.5. The summed MC LL (author quirk) gives 50.4; the
  averaged one gives 77.7, close to Loss 79.7. The ratio scores (NP_seq, WPMIA) are
  rank-invariant to this. The black-box likelihood estimate works on PubMed; the contrast
  does not (γ sweep 0 → 65.5, 1 → 52.9). Date-only controls are at chance on both domains
  (47.6, 51.1): almost no MIMIR text mentions a year ≥ 2021.
- **03:25, shared-GPU incident.** Another user's process started on the GPU of one of our
  machines at about 02:57:46, seconds before a follow-up job (our worker checks before each
  unit; this was a start-up race). We stopped our processes at 03:25 and kept the partial
  filter-check shard 0 (393/600 units), which was resumed from those caches on another
  machine; the two diagnostic configurations queued there moved too. From then on every GPU
  was checked each minute. That machine's primary MIMIR caches had been copied before (02:58).
- **03:55, exact-logit diagnostic** (post hoc; `results/mimir/diag.json`).
  - Exact contrast, eval, for {deduped, non-deduped} × {100-word shots, full shots past 2,048
    positions}:

    | | cut, deduped | cut, non-deduped | full, deduped | full, non-deduped |
    |---|---|---|---|---|
    | Wikipedia | 47.6 | 43.9 | 50.7 | 49.4 |
    | PubMed | 55.8 | 55.9 | 42.3 | 39.4 |

  - LL is the same across all configurations (67.4–67.5 / 78.1–78.2). NP_seq is 59–69 on
    Wikipedia and 77–80 on PubMed.
  - No configuration brings the contrast near Table 16 (65.7 / 77.9). Neither the shot cut
    nor the dedup choice explains the gap.
  - The Table 16 WPMIA values sit next to Loss / NP_seq, which we do reproduce. The authors
    also ship a MIMIR τ/γ sweep (`upstream/scripts/run_wpmia_mimir_tau_gamma_sweep.sh`, γ ∈ {0, …, 1};
    it writes every setting and selects none), so the setting behind Table 16 is unknown.
    Our descriptive eval sweeps peak at 56.0 (Wikipedia, γ = 0) and 65.5 (PubMed, γ = 0).
- **Contrast numerics** (`results/mimir/contrast_numerics.json`). The sampler-path and
  full-pass exact computations differ by a median of 1–2 nats per summed LL (bf16), against
  a median |L_nm − L_m| of only 3.5 (Wikipedia) and 9.9 (PubMed) nats out of |L_0| ≈ 600–650.
  Per-text contrasts agree only at Spearman 0.83–0.92; LL agrees to 0.04 AUROC points.
  The MC contrast numerator is 0.74% / 1.06% of |L_0| on MIMIR vs. 5.15% on WikiMIA
  (Pythia-2.8B): the prefixes barely distinguish themselves on MIMIR.
- **03:58,** filter-check sampling complete (shard 0 resumed from the partial caches; 750
  distinct files, no duplicates). Raw caches stay outside git (`data/`).
- **04:05, prespecified 13-gram/0.8 filter check (Wikipedia).** Same 250 eval members, 250
  non-members from the 13-gram/0.8 filter. Everything is at chance: Loss 49.9 [45.3, 54.6],
  Min-K%++ 53.4, WPMIA 51.0 [45.6, 56.5], exact contrast 43.9, date-only 47.8. Influence
  Δ +0.8 / +0.3 / +0.3 (n.s.); relative MSE 1.78 → 1.16 at M = 20. With the members fixed,
  the non-member filter alone moves Loss from 68.6 to 49.9. New sampling: 2.44 GPU-h. The
  superseded partial copy of shard 0 was moved out of the cache directory before featurizing.

### Post hoc audit of Table 16's WPMIA values, 2026-12-07 (`experiments/mimir_audit.py`; no GPU, no new sampling)

- **Trigger.** Our 2.8B MIMIR results at τ = 0.2, γ = 1 are at chance. The authors' released
  Pythia-160M MIMIR sweep (`upstream/logs/wpmia/mimir_ngram_7_0.2_pythia-160m_wpmia_sweep.csv`)
  is at chance there too.
- **Reporting set (verified in the code).**
  - The sweep script reruns `simmia.benchmark` on the default run's cache:
    `simmia_out/mimir/<split>/<model>/<domain>/10` (`run.py:85`, `run_wpmia.sh:100`, sweep
    script lines 25 and 383).
  - It sweeps the 25 settings τ ∈ {0.03, 0.05, 0.1, 0.2, 0.5} × γ ∈ {0, …, 1}.
  - Each setting is scored on all cached records (`run.py:152`), that is every text except the
    10 + 10 shots (`benchmark.py:133–144`).
  - `options.py` has no validation or calibration option.
  - The CSV has 175 rows, all `ok`: 25 distinct settings per domain, one cache per domain.
- **160M (verified).**
  - Each of the seven Table 16 WPMIA values equals the domain's best of the 25 settings (rank 1).
    The matching settings:
    - Wikipedia: τ 0.5, γ 0.25 or 0.5;
    - GitHub and HackerNews: τ 0.03, γ 0;
    - Pile-CC and PubMed: τ 0.5, γ 0;
    - ArXiv: τ 0.5, γ 0.5;
    - DM Mathematics: τ 0.03, γ 0.75.
  - At τ 0.2, γ 1 the average is 48.6 vs. 71.1 published.
- **2.8B (hypothesis only; no author logs).**
  - Our MC grid on eval peaks at τ 0.5, γ 0: 56.4 (Wikipedia) and 69.2 (PubMed).
  - At γ = 1, exact logits never exceed 55.9; at γ ≤ 0.5 they reach 68.9 and 79.9.
  - A gap of about 9 points to Table 16 remains unexplained (see `FINDINGS.md` §5).
- **Checks.**
  - An independent re-implementation of the MC grid (raw cosine arrays plus sklearn, without our
    scoring code) agrees exactly. Its τ = 0.2 row equals the stored γ sweep.
  - Exact-logit AUROCs recomputed from `data/diag/*.json` equal `results/mimir/diag.json`.
- **Paper statements checked.**
  - τ = 0.2 "across the MIMIR domains without additional tuning" (App. D).
  - "γ = 1.0 as the default contrast strength in all experiments" (Sec. 4.3).
- **Outputs.** `results/mimir/audit_160m.json` (needs only git), `results/mimir/audit_2p8b.json`
  (needs the caches and `data/diag`), and Figure 7.
