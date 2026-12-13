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
# known truncation in place of the detection model (journal version): giant planets and brown dwarfs
for cut in 0.2 0.3 0.4 0.5; do
  for beta in 1.0 0.65; do
    "$PYTHON" code/12_simulate_slopes.py --set q_below_0.1 --beta $beta --nsim 5000 --cut $cut --tag cut$cut
  done
done
# detection made to depend on the orbital inclination (Appendix B.3, code/35_detection_coupling.py)
"$PYTHON" code/12_simulate_slopes.py --set giant_planets --beta 1.0 --nsim 2000 --fractions --tag adopted
"$PYTHON" code/12_simulate_slopes.py --set giant_planets --beta 1.0 --nsim 2000 --fractions --gamma_act 2.4 --tag detact
"$PYTHON" code/12_simulate_slopes.py --set giant_planets --beta 1.0 --nsim 2000 --fractions --gamma_thr 8 --tag detthr
"$PYTHON" code/12_simulate_slopes.py --set q_below_0.1 --beta 1.0 --nsim 5000 --gamma_act 2.4 --tag detact
"$PYTHON" code/12_simulate_slopes.py --set q_below_0.1 --beta 1.0 --nsim 5000 --gamma_thr 8 --tag detthr
# mixture of isotropic spins and an aligned component (Section 5.2, code/38_physics_numbers.py)
for group in q_below_0.1 stellar_companions; do
  for beta in 1.0 0.65; do
    "$PYTHON" code/12_simulate_slopes.py --set $group --beta $beta --nsim 5000 --mix --tag mix
  done
done
