#!/bin/bash
# All slope simulations used by 13_dispersion.py, 14_text_numbers.py, 15_figure1.py and 17_figure2.py (run from the top-level directory).
set -e
PYTHON=${PYTHON:-python}
for group in giant_planets brown_dwarfs q_below_0.1 stellar_companions; do
  for beta in 1.0 0.65; do
    "$PYTHON" code/12_simulate_slopes.py --set $group --beta $beta --nsim 5000     # Table 1: enough samples that rounding is stable
  done
done
# simulated field reference conditioned on detection (Appendix C)
for spec in "giant_planets 1.0" "q_below_0.1 1.0" "q_below_0.1 0.65"; do
  read -r group beta <<< "$spec"
  "$PYTHON" code/12_simulate_slopes.py --set $group --beta $beta --nsim 5000 --reference detected --tag detref
done
# giant planets and brown dwarfs split at e = 0.4 (Section 5.2)
for half in low high; do
  for beta in 1.0 0.65; do
    "$PYTHON" code/12_simulate_slopes.py --set q_below_0.1 --beta $beta --nsim 5000 --ecc $half --tag ecc_$half
  done
done
