# WPMIA course project: development instructions

Start with `README.md` (overview, settings, commands), `FINDINGS.md` (conclusions) and
`NOTES.md` (decisions and provenance). The experiments are complete. Do not start new
experiments or GPU jobs unless asked.

Central question: can WPMIA reach comparable or better membership-inference performance with
fewer queries by allocating its sampling budget better, and does any gain survive outside
WikiMIA's temporal confounding?

## Rules

- Our code is in `wpmia/`, `experiments/` and `tests/`. Never edit `src/simmia` (the authors'
  package, which carries their attribution) or `upstream/` (the authors' scripts, kept
  verbatim).
- Keep code minimal and readable. Fail loudly rather than produce silently invalid results.
  Investigate surprises.
- Never tune on the evaluation split. Policy hyperparameters are chosen on `dev` only. The
  MIMIR runs use the policy frozen from WikiMIA.
- Compare methods on identical examples. Report AUROC, TPR@5%FPR, query and token counts, and
  paired bootstrap CIs.
- Keep these pairs separate:
  - independent sampling seeds vs. resampling one cache;
  - simulated query savings vs. measured wall-clock time.
- Labels are imperfect proxies. Make no claims about detecting arbitrary private records, and
  none about DP.
- Never edit `results/` by hand. Regenerate it with `experiments.summary` and
  `experiments.final_figures`.
- MIMIR is gated: its texts and manifests (`manifests/mimir/`) never go into git.
- The repository is public. Keep machine names, personal paths, credentials and lab
  infrastructure out of tracked files and commit messages. Machine-specific instructions go in
  the git-ignored `CLAUDE.local.md`.
- Record decisions and measurements in `NOTES.md`, briefly.

Tests: `.venv/bin/python -m pytest tests -q`.
