# WPMIA: Reproduction, Query Efficiency, and Benchmark Confounding

We reproduce *Black-Box Membership Inference via Word-Level Probability Estimation* (WPMIA;
Niu, Ge and Huang, EMNLP 2026) from the authors' code. WPMIA infers membership from sampled text
alone. For each word of a candidate text, it estimates the word's probability by sampling
continuations, then contrasts the text's estimated likelihood under member and non-member
prefix shots. Beyond the reproduction, we study how many queries the attack needs and whether
influence-guided allocation of the sampling budget reduces that number. We also test whether
the signal survives WikiMIA's temporal confounding. This is a Privacy in AI course project at
École Polytechnique.

## Findings

Scores are AUROC (%). Brackets are 95% bootstrap CIs. [`FINDINGS.md`](FINDINGS.md) gives the
evidence and interpretation, and [`results/summary.md`](results/summary.md) lists every number.

1. **Reproduction.** On WikiMIA-32 with Pythia-6.9B, WPMIA reaches 84.8 [81.9, 87.6]; the
   paper reports 84.8. All 14 cells of Tables 3 and 4 fall inside our CIs.
2. **Sampling budget.** At M = 20 samples per word, random subsets of an M = 100 cache reach
   80.2. Frequency-sorted truncation of the same cache, which the released scripts implement,
   gives 71.7, close to the 71.8 the paper reports. The published budget curve is therefore
   consistent with truncation. Without the authors' run logs, we cannot confirm the exact
   commands behind it.
3. **Adaptive allocation.** At equal budgets of M = 20 and 40, influence-guided allocation
   gains +1.0 to +1.5 AUROC points over uniform sampling; it gains nothing significant at
   M = 10. At M = 20 it matches uniform sampling with about 27% fewer queries (25–28%). We
   simulated these savings by replaying cached samples. The wall-clock saving (+2 to +9% at
   M = 20) comes from a cost model fitted to measured timings, not from a live adaptive run.
4. **Temporal confounding** (post hoc). A model-free score based on the latest year a text
   mentions reaches 94.7. That figure uses a post hoc convention: texts without a year are
   placed at the median year. Placing them at 2000 instead gives 83.7. Removing the 7.7% of
   word positions that contain digits reduces WPMIA to 60–63.
5. **MIMIR.** We did not reproduce the reported WPMIA performance.
   - With Pythia-2.8B-deduped (250 + 250 texts per domain), WPMIA scores 46.8 [41.8, 51.8] on
     Wikipedia and 52.9 [47.9, 58.1] on PubMed Central. The paper reports 65.7 and 77.9.
   - Loss on the same texts is close to the published values.
   - Both CIs include chance. This is one model and one sampling seed, under an adapted
     protocol: prefix shots are cut to 100 words to fit Pythia's 2,048-token context. It
     therefore does not show that WPMIA fails on MIMIR in general.
   - **Verified (post hoc audit):** for Pythia-160M, every Table 16 WPMIA value equals the best
     of the authors' 25 released τ/γ settings for its domain. All settings are scored on the
     same evaluation records, with no calibration split. At the stated setting (τ = 0.2,
     γ = 1), their released run averages 48.6, against 71.1 published (Figure 7).
   - **Not established:** the same for the 2.8B values. Our data are consistent with it: γ = 1
     stays at chance even with exact logits, while γ = 0 reaches Table 16's range. But the
     authors released no 2.8B logs, and about 9 points of the gap remain unexplained.
6. **Estimation vs. inference.**
   - The allocation reduced estimation error in every setting we measured: by 23–28% against
     an independent seed on WikiMIA, and by about 35% on a split-half measure on MIMIR.
   - Its AUROC gain shrinks without digit positions and is absent on MIMIR.
   - In the settings we tested, the gain in membership inference does not generalize beyond
     WikiMIA's temporal confounding.

## Installation

You need Python 3.12 and [uv](https://docs.astral.sh/uv/). With plain `pip`, run the same
installs inside a Python 3.12 venv.

```bash
uv venv --python 3.12 .venv
uv pip install --python .venv -r requirements.txt
uv pip install --python .venv --no-deps -e .   # the authors' simmia package (src/simmia)
.venv/bin/python -m pytest tests -q            # smoke test: CPU, about 2 min, downloads Pythia-70M
```

GPU inference needs only `requirements-gpu.txt` and one CUDA GPU. We used RTX 3090s (24 GB)
in bf16; peak memory was 14 GiB for Pythia-6.9B. WikiMIA, Pythia and all-MiniLM-L6-v2 are
public on the Hugging Face Hub. MIMIR (`iamgroot42/mimir`) is gated: accept its terms and run
`huggingface-cli login`.

## Reproducing the results

Run the commands from the repository root with `.venv/bin/python` (or activate the venv).

**1. Regenerate the summary and figures from the committed outputs.** This runs on CPU in
seconds and needs nothing outside git.

```bash
python -m experiments.mimir_audit published --out results/mimir/audit_160m.json   # Table 16 audit, 160M
python -m experiments.summary         # results/summary.md
python -m experiments.final_figures   # results/final/*.png
```

**2. Recompute the analyses from cached samples (CPU).** The caches are not in git: they hold
1.6 GB of `data/caches/<campaign>/<dir>/*.npz`, produced by step 3. The scripts embed the
samples with MiniLM, then run every analysis. Each module's docstring gives its standalone
command. The gray-box scores use token log-probabilities that the sampler stored during
inference, so this step needs no model forward pass. The exceptions are the MIMIR exact-logit
diagnostic and the 2.8B part of the Table 16 audit: they read `data/diag/`, which step 3
produces on a GPU.

```bash
experiments/run_all.sh                                        # WikiMIA: p69b_s0 p69b_s1 p28b_s0
python -m wpmia.mimir --out manifests/mimir --lock manifests/mimir.lock.json   # gated MIMIR texts
python -m wpmia.mimir --filter-check-from manifests/mimir/mimir-wiki7.json --split ngram_13_0.8 \
    --out manifests/mimir --lock manifests/mimir-filter-check.lock.json
experiments/run_mimir.sh mimir-wiki7 mimir-pmc7 mimir-wiki13
```

The rebuilt MIMIR manifests match the committed lock files: `git diff --exit-code manifests/`
passes. `manifests/wikimia32.json` is committed; `python -m wpmia.manifest --length 32 --out
manifests/wikimia32.json` rebuilds it.

**3. Fully reproduce through fresh GPU inference.** One sampler call per campaign; the table
below gives each campaign's settings.

```bash
python -m wpmia.sampler --manifest manifests/wikimia32.json --model EleutherAI/pythia-6.9b \
    --revision c0e3eee36dc47af0c49f361c74cfe459c09f7f23 --seed 0 --targets 20,40,70,100 \
    --out data/caches/p69b_s0/gpu0
```

| Campaign | `--model` | `--revision` | `--manifest` | `--seed` |
|---|---|---|---|---|
| `p69b_s0`, `p69b_s1` | `EleutherAI/pythia-6.9b` | `c0e3eee36dc47af0c49f361c74cfe459c09f7f23` | `manifests/wikimia32.json` | 0, 1 |
| `p28b_s0` | `EleutherAI/pythia-2.8b` | `2a259cdd96a4beb1cdf467512e3904197345f6a9` | `manifests/wikimia32.json` | 0 |
| `d28b_s0_mimir-{wiki7,pmc7,wiki13}` | `EleutherAI/pythia-2.8b-deduped` | `7d977fed8c4ce9649816af8cd5fe36a639cbe5b2` | `manifests/mimir/mimir-{wiki7,pmc7,wiki13}.json` | 0 |

- **Resuming.** Jobs resume where they stopped.
- **Sharding.** Random streams are seeded per text, condition and round, so splitting a
  campaign with `--shard i --num-shards n` does not change which random numbers each sample
  uses. Identical samples also require the same GPU type, software versions (`requirements-gpu.txt`)
  and decoding settings (bf16, top-k 20, 3 new tokens).
- **Measured cost.** On RTX 3090s, sampling took 4.6 GPU-h for the three WikiMIA campaigns and
  13.8 GPU-h for MIMIR. These figures come from the timings stored in the caches.

The post hoc MIMIR diagnostic runs exact forward passes, with no sampling, on a GPU. We
estimate it took about 0.8 GPU-h, from job timestamps. Afterwards, `run_mimir.sh` (step 2)
aggregates it.

```bash
python -m wpmia.mimir --full-prefixes manifests/mimir/mimir-wiki7.json manifests/mimir/mimir-pmc7.json \
    --out manifests/mimir/full-prefixes.json
for d in mimir-wiki7 mimir-pmc7; do for p in cut full; do
  python -m experiments.exact_contrast --manifest manifests/mimir/$d.json --prefixes $p --out data/diag/${d}_${p}_d28b.json \
      --model EleutherAI/pythia-2.8b-deduped --revision 7d977fed8c4ce9649816af8cd5fe36a639cbe5b2
  python -m experiments.exact_contrast --manifest manifests/mimir/$d.json --prefixes $p --out data/diag/${d}_${p}_p28b.json \
      --model EleutherAI/pythia-2.8b --revision 2a259cdd96a4beb1cdf467512e3904197345f6a9
done; done
```

## Repository

```
wpmia/        sampler (GPU), scoring, allocation policy, metrics, dataset manifests
experiments/  one module per analysis; run_all.sh (WikiMIA), run_mimir.sh (MIMIR)
tests/        sampler correctness, equivalence with the author code, allocation
manifests/    WikiMIA-32 manifest; MIMIR lock files (texts are gated)
results/      JSON outputs, summary.md, final/ (figures)
src/simmia/   the authors' package, unchanged
upstream/     the authors' scripts and released outputs that we cite, unchanged
```

## References

- Niu, Ge, Huang. *Black-Box Membership Inference via Word-Level Probability Estimation.*
  EMNLP 2026. Code: [niusj03/WPMIA](https://github.com/niusj03/WPMIA). This repository forks
  [niusj03/Enhanced-black-box-MIA](https://github.com/niusj03/Enhanced-black-box-MIA) at
  `da5ac1e`.
- Yi, Li. *Membership Inference on LLMs in the Wild* (SimMIA). arXiv:2601.11314, 2026. The
  authors' code builds on this codebase; `LICENSE` is its MIT license.
- Shi et al. *Detecting Pretraining Data from Large Language Models* (WikiMIA). ICLR 2024.
- Duan et al. *Do Membership Inference Attacks Work on Large Language Models?* (MIMIR).
  COLM 2024.
- Zhang et al. *Min-K%++.* ICLR 2025.
- Kaneko et al. *Sampling-based Pseudo-Likelihood for Membership Inference Attacks.* Findings of
  ACL 2025.
- Das, Zhang, Tramèr. *Blind Baselines Beat Membership Inference Attacks for Foundation
  Models.* 2024.
- Biderman et al. *Pythia.* ICML 2023.
