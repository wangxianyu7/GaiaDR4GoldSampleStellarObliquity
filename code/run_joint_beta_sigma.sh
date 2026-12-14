#!/bin/bash
# Joint constraint on the amplitude exponent beta and the obliquity dispersion sigma, with the selection parameters refitted
# at each beta and marginalised over their posterior (Appendix B.3).  Run from the top-level directory.
# Step 1 needs jax and numpyro (set PYJAX to that python); its outputs, data/selection/draws/, are shipped with the release,
# so steps 2 and 3 can be run alone with:  bash code/run_joint_beta_sigma.sh --skip-fits
set -eo pipefail
PYJAX=${PYJAX:-python}
PYTHON=${PYTHON:-python}
mkdir -p outputs
BETAS="0.3 0.4 0.5 0.6 0.65 0.7 0.8 0.9 1.0 1.1 1.2"
if [ "${1:-}" != "--skip-fits" ]; then
  for group in giant_planets brown_dwarfs; do
    for beta in $BETAS; do
      "$PYJAX" code/selection_model/fit_selection.py --group $group --beta $beta
    done
  done
  for beta in 0.65 1.0; do
    "$PYJAX" code/selection_model/fit_selection.py --group stellar_companions --beta $beta
  done
fi
: > outputs/12_simulations_marg.log
for group in giant_planets q_below_0.1; do
  for beta in $BETAS; do
    "$PYTHON" code/12_simulate_slopes.py --set $group --beta $beta --nuisance draws --tag marg --nsim 5000 | tee -a outputs/12_simulations_marg.log
  done
done
"$PYTHON" code/20_joint_beta_sigma.py | tee outputs/20_joint_beta_sigma.log
