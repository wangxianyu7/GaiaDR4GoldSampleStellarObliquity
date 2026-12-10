#!/bin/bash
# Full rerun after a change of the sample definition: selection-model fits first, then everything else (run from the top-level directory).
# Needs two interpreters: PYJAX with jax and numpyro for the fits, and the default python for the rest. About 3 h.
set -eo pipefail
PYJAX=${PYJAX:-python}
export OMP_NUM_THREADS=1
mkdir -p outputs
echo "[$(date '+%H:%M:%S')] posterior draws of the selection model"
for group in giant_planets brown_dwarfs; do
  for beta in 0.3 0.4 0.5 0.6 0.65 0.7 0.8 0.9 1.0 1.1 1.2; do
    "$PYJAX" code/selection_model/fit_selection.py --group $group --beta $beta
  done
done
for beta in 0.65 1.0; do
  "$PYJAX" code/selection_model/fit_selection.py --group stellar_companions --beta $beta
done
echo "[$(date '+%H:%M:%S')] run_all.sh"
bash run_all.sh            # any failing step stops this script with a non-zero status
echo "[$(date '+%H:%M:%S')] finished"
