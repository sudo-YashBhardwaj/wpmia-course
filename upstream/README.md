# Author material not used by our pipeline

These files come unchanged from the authors' repository,
[niusj03/Enhanced-black-box-MIA](https://github.com/niusj03/Enhanced-black-box-MIA) at commit
`da5ac1e` (tag `author-baseline-2026-12-04`). We moved them here from the repository root.
Paths inside the scripts are still relative to that root. The authors' README is
[at the same commit](https://github.com/niusj03/Enhanced-black-box-MIA/blob/da5ac1e/README.md).

The authors' Python package, `src/simmia`, stays at the root because our code imports it.

We use three kinds of file here as evidence:

- `scripts/` and `scripts_output_rebuttal/*.sh` are the authors' experiment scripts. Our
  audit of the sampling budget behind Fig. 3b and Table 13, and of the MIMIR τ/γ sweep, cites
  them by line number (see `FINDINGS.md`).
- `scripts_output_rebuttal/mechanism/wikimia_pythia69b_prefix_mechanism_per_target.csv` holds
  the authors' per-target log-likelihoods. `wpmia/manifest.py` checks our WikiMIA split against
  it, and `experiments/compare_authors.py` compares our estimates with it.
- `logs/wpmia/*.csv` are the authors' released τ/γ sweeps. `NOTES.md` compares them with the
  paper's tables.

`drawfig/` holds the authors' figure scripts and the figures they produce.
