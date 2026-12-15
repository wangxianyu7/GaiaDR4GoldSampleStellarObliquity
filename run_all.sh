#!/bin/bash
# Reproduce every number, table entry and figure of the Letter from data/ (run from the top-level directory).
# Measured: 2 h 20 min on a Mac mini (Apple M6, 12 cores, 16 GB, macOS 27) with 9 worker processes (2026-12-13).
# Most of it is code/33_bias_tests.py (1 h), the permutations of code/10_slopes.py, code/19_adjustment_check.py and
# code/31_gaia_epoch.py, and the simulations of code/run_simulations.sh.
# Set PYTHON to choose the interpreter (default: python).
set -eo pipefail      # a script that fails behind '| tee' must stop the run
export OMP_NUM_THREADS=1
export PYTHON=${PYTHON:-python}
mkdir -p outputs
"$PYTHON" code/00_selfcheck.py                                              # core statistics refuse invalid input and agree with scipy
"$PYTHON" code/10_slopes.py          | tee outputs/10_slopes.log            # Table 1: slopes and significances, split at e = 0.4
"$PYTHON" code/11_field_control.py   | tee outputs/11_field_control.log     # Section 3.2: field-star control
bash      code/run_simulations.sh    > outputs/12_simulations.log           # Section 3.3, Appendix D: simulated slopes
bash      code/run_joint_beta_sigma.sh --skip-fits                          # Appendix B.3, Figure B1(b): selection parameters marginalised, beta free
"$PYTHON" code/19_adjustment_check.py | tee outputs/19_adjustment_check.log  # Sections 4.1 and 4.3, Table B1, Appendix A
"$PYTHON" code/13_dispersion.py      | tee outputs/13_dispersion.log        # Table 1 dispersions, Section 4.2, Appendix D
"$PYTHON" code/14_text_numbers.py    | tee outputs/14_text_numbers.log      # Section 2.2 counts, Sections 5.1 and 5.2
"$PYTHON" code/15_figure1.py                                                # Figure 1
"$PYTHON" code/40_figure_model.py                                           # Figure 2: graphical model of the forward model
"$PYTHON" code/17_figure2.py         | tee outputs/17_figure2.log           # Figure 3
"$PYTHON" code/18_period_errors.py   | tee outputs/18_period_errors.log     # Appendix B.1: period errors and per-sector periods
"$PYTHON" code/21_inclination_error_scan.py | tee outputs/21_inclination_error_scan.log   # Section 4.1: cuts on the inclination uncertainty
"$PYTHON" code/22_sample_properties.py --cdf | tee outputs/22_sample_properties.log      # Appendix A, Figure A1
"$PYTHON" code/24_discussion_numbers.py | tee outputs/24_discussion_numbers.log          # Sections 5.1 and 5.2
"$PYTHON" code/26_wide_binary_hosts.py | tee outputs/26_wide_binary_hosts.log           # Sections 2.2 and 5.2: hosts in resolved wide binaries
"$PYTHON" code/27_reference_and_periods.py | tee outputs/27_reference_and_periods.log   # Sections 3.2 and 4.1, Table B1, Appendices A and B.1
"$PYTHON" code/30_detection_vs_inclination.py | tee outputs/30_detection_vs_inclination.log   # Section 4.1: detection of rotation against inclination
"$PYTHON" code/31_gaia_epoch.py | tee outputs/31_gaia_epoch.log                         # Appendix E, Section 4.3: Gaia DR4 epoch photometry
"$PYTHON" code/32_known_truncation.py | tee outputs/32_known_truncation.log                  # Appendix B.3, Table B1 Case 21: known truncation
"$PYTHON" code/33_bias_tests.py | tee outputs/33_bias_tests.log                           # Appendix B, Table B1: slopes and contrast under alternative analyses
"$PYTHON" code/34_table_bias.py | tee outputs/34_table_bias.log                           # Table B1 in LaTeX
"$PYTHON" code/35_detection_coupling.py | tee outputs/35_detection_coupling.log           # Appendix B.3: detection depending on orbital inclination
"$PYTHON" code/36_contrast_validation.py | tee outputs/36_contrast_validation.log         # Section 4.3: bootstrap and stratified tests of the contrast
"$PYTHON" code/37_figure_b1.py | tee outputs/37_figure_b1.log                             # Figure B1
"$PYTHON" code/39_influence.py | tee outputs/39_influence.log                             # Appendix B.1: influence diagnostics
"$PYTHON" code/41_companion_light.py | tee outputs/41_companion_light.log                 # Appendix B.2 and Section 4.3: companion light, Rossby numbers
"$PYTHON" code/42_rvs_orbits.py | tee outputs/42_rvs_orbits.log                         # Section 2.1: Gaia RVS orbits of the gold hosts
"$PYTHON" code/44_sc_comparison.py | tee outputs/44_sc_comparison.log                 # Comparison with Sagynbayeva & Casey (2026): their statistic, by mass ratio among K dwarfs
"$PYTHON" code/38_physics_numbers.py | tee outputs/38_physics_numbers.log           # Section 5.2, Summary: tidal times, sample size
