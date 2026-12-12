# Gaia DR4 gold-sample stellar obliquity: code and data

Code and data for the analysis of rotational modulation from the TESS All-Sky Rotation Survey (TARS) of the hosts of
*Gaia* DR4 gold-sample companions, as a function of the orbital inclination.

## Read

`walkthrough.ipynb` follows the analysis from the sample to the obliquity dispersions, in the order of the paper, and is
saved with its outputs, so it can be read on GitHub without running anything. The core steps (the amplitude residual,
the Theil–Sen slope with its permutation test, and one simulated sample) are written out in plain numpy and checked against
the scripts.

## Review

Independent checks are welcome, including AI-assisted reviews. `REVIEW_PROMPT.md` gives a ready-to-use prompt; please post
reports as an issue with the *AI-assisted review* template.

## Reproduce

    bash run_all.sh          # from the repository root; about 1 h on 9 cores

`run_all.sh` runs every script in `code/` from the tables in `data/` and writes `outputs/`, including the slope simulations
(`code/run_simulations.sh`). `run_after_sample_change.sh` first refits the selection model for each group and amplitude exponent
(`code/selection_model/fit_selection.py`, which needs jax and numpyro; set `PYJAX` to that interpreter) and then runs `run_all.sh`.

Requirements: the versions in `environment.txt`. Platform: macOS or Linux; the permutations and simulations use `multiprocessing`
with the `fork` start method, so Windows is not supported. The number of worker processes is min(9, number of CPUs); set the
environment variable `N_CPU` to change it. Figures use LaTeX text rendering when `latex` is installed, and matplotlib's mathtext otherwise.

Notes. The selection model is fitted on the hosts the simulations use (quality rule 2 applied to detected and undetected
hosts alike). It includes the rotation period: detected hosts enter with their TARS period, while undetected hosts and every
simulated host take periods from the 200 TARS field rotators nearest in Teff and T mag, weighted by their inverse detection
probability (`common.twin_log_periods`, `common.period_weights`). `--no_period` in `fit_selection.py` and `12_simulate_slopes.py`
reproduces the earlier model without period (`data/selection/draws/*_noperiod.json`).

## Data

`data/` holds small tables derived from public catalogs, so no download is needed to reproduce the results.

| File or directory | Content | Source, and how to rebuild |
|---|---|---|
| `data/gaia/` | DR4 orbits and dark-companion validation, host parameters, DR4 to DR3 identifiers | *Gaia* DR4 archive; `code/01_query_gaia.py` with `queries/*.adql` (needs an archive login) |
| `data/tars/` | TARS rows of the hosts, field rotators (reference stars), a 2% sample of searched field stars, per-sector periods of the hosts | TARS tables 2 and 4 (Boyle, Bouma & Mann 2026), https://doi.org/10.5281/zenodo.19917941 (table 4 is 13 GB); `code/02_extract_tars.py` |
| `data/tars/excluded_from_field.csv` | TIC identifiers of the hosts and of known transiting-planet hosts, kept out of the field-star samples | input of `code/02_extract_tars.py` |
| `data/sample.csv` | one row per DR4 orbit, with host parameters, TARS period and amplitude, amplitude residual | `code/03_build_sample.py` from `data/gaia/` and `data/tars/` |
| `data/selection/detection_threshold.json` | TESS detection threshold of the simulations | `code/04_detection_threshold.py` (`--check` compares with the shipped file) |
| `data/selection/draws/`, `settings.json` | posterior draws of the selection model for each group and amplitude exponent, and the fit settings | `code/selection_model/fit_selection.py` |
| `data/gaia_epoch/` | G-band epoch photometry of the searched hosts and their Ca II triplet activity index | *Gaia* DR4 archive (DataLink, `gaiadr4.ap_emission`); `code/06_fetch_gaia_epoch.py` (a few hours) |
| `data/wide_binaries/` | flag for hosts in resolved wide binaries | El-Badry, Rix & Heintz (2021), https://zenodo.org/record/4435257 (1.4 GB); `code/05_wide_binaries.py` |

The field-star sample of `02_extract_tars.py` is deterministic (TIC identifier modulo 50), so a rebuild gives the same tables.
`SHA256SUMS` lists the checksums of all files.

## Licence

MIT (see `LICENSE`). The derived tables keep the terms of the catalogs they come from.
