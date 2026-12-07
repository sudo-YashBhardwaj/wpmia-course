#!/bin/bash
# MIMIR external validation: featurize each domain at M=100 and run the unchanged analyses with the
# domain's manifest and the policy frozen from WikiMIA (Pythia-2.8B dev tuning). Then aggregate.
#   usage: experiments/run_mimir.sh [mimir-wiki7 mimir-pmc7 mimir-wiki13]
set -euo pipefail
cd "$(dirname "$0")/.."
PY=.venv/bin/python
FROZEN=results/p28b_s0/adaptive/adaptive.json
domains=${*:-mimir-wiki7 mimir-pmc7}
for d in $domains; do
  M=manifests/mimir/$d.json; F=data/features/${d}_m100.npz; R=results/$d; C=(data/caches/d28b_s0_$d/*)
  if [ "$d" = mimir-wiki13 ]; then  # filter check: new non-members + the wiki7 eval members, same prefixes
    $PY -m wpmia.mimir --combine manifests/mimir/mimir-wiki7.json manifests/mimir/mimir-wiki13.json --out manifests/mimir/$d-eval.json
    M=manifests/mimir/$d-eval.json; C=(data/caches/d28b_s0_mimir-wiki13/* data/caches/d28b_s0_mimir-wiki7/*)
  fi
  mkdir -p $R
  $PY -m experiments.featurize --caches "${C[@]}" --manifest $M --m 100 --out $F
  $PY -m experiments.adaptive --features $F --manifest $M --frozen $FROZEN --out $R/adaptive
  $PY -m experiments.likelihood --features $F --caches "${C[@]}" --manifest $M --out $R/likelihood
  $PY -m experiments.costs --caches "${C[@]}" --manifest $M --out $R/costs.json
  $PY -m experiments.reproduce --features $F --manifest $M --out $R/p0  # descriptive: components, γ, budget curve
done
$PY -m experiments.external --domains $(ls -d results/mimir-* | xargs -n1 basename | grep -v -- "-eval") --out results/mimir/external.json
# Post hoc exact-logit diagnostic: AUROCs of the GPU outputs in data/diag/ (see README), and numerics.
if compgen -G "data/diag/*.json" > /dev/null; then
  $PY -m experiments.external_diag --inputs data/diag/*.json --out results/mimir/diag.json
  $PY -m experiments.contrast_numerics --out results/mimir/contrast_numerics.json
  $PY -m experiments.mimir_audit grid --out results/mimir/audit_2p8b.json  # post hoc Table 16 audit
fi
