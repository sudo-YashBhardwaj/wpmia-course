#!/bin/bash
# WikiMIA: featurize each campaign's caches at M=100 and run every analysis on them.
#   usage: experiments/run_all.sh [campaign ...]   (default: p69b_s0 p69b_s1 p28b_s0)
# Reads data/caches/<campaign>/<dir>/*.npz (wpmia.sampler output); writes results/<campaign>/.
set -euo pipefail
cd "$(dirname "$0")/.."
PY=.venv/bin/python
for c in ${*:-p69b_s0 p69b_s1 p28b_s0}; do
  [ -d data/caches/$c ] || continue
  $PY -m experiments.featurize --caches data/caches/$c/* --m 100 --out data/features/${c}_m100.npz
  $PY -m experiments.reproduce --features data/features/${c}_m100.npz --out results/$c/p0
  $PY -m experiments.coverage --features data/features/${c}_m100.npz --out results/$c/coverage
  $PY -m experiments.adaptive --features data/features/${c}_m100.npz --out results/$c/adaptive
  $PY -m experiments.likelihood --features data/features/${c}_m100.npz --caches data/caches/$c/* --out results/$c/likelihood
  $PY -m experiments.shift --features data/features/${c}_m100.npz --adaptive results/$c/adaptive/adaptive.json --out results/$c/shift
  $PY -m experiments.confounding --features data/features/${c}_m100.npz --caches data/caches/$c/* \
      --adaptive results/$c/adaptive/adaptive.json --out results/$c/confounding
  $PY -m experiments.costs --caches data/caches/$c/* --out results/$c/costs.json
  case $c in p69b_*) $PY -m experiments.compare_authors --features data/features/${c}_m100.npz --out results/$c/compare_authors.json ;; esac
done
if [ -f data/features/p69b_s0_m100.npz ] && [ -f data/features/p69b_s1_m100.npz ]; then
  $PY -m experiments.seeds --a data/features/p69b_s0_m100.npz --b data/features/p69b_s1_m100.npz \
      --adaptive results/p69b_s0/adaptive/adaptive.json --out results/seeds
fi
$PY -m experiments.adaptive_check --campaigns p69b_s0 p69b_s1 p28b_s0 --out results/adaptive_check.json
