# Gaia DR4 gold-sample stellar obliquity: code and data

Code and data for the analysis of rotational modulation from the TESS All-Sky Rotation Survey (TARS) of the hosts of
*Gaia* DR4 gold-sample companions, as a function of the orbital inclination.

## Reproduce

    bash run_all.sh          # from the repository root; about 1 h on 9 cores

`run_all.sh` runs every script in `code/` from the tables in `data/` and writes `outputs/`, including the slope simulations
(`code/run_simulations.sh`). `run_after_sample_change.sh` first refits the selection model for each group and amplitude exponent
(`code/selection_model/fit_selection.py`, which needs jax and numpyro; set `PYJAX` to that interpreter) and then runs `run_all.sh`.

Requirements: the versions in `environment.txt`. Platform: macOS or Linux; the permutations and simulations use `multiprocessing`
with the `fork` start method, so Windows is not supported. The number of worker processes is min(9, number of CPUs); set the
environment variable `N_CPU` to change it. Figures use LaTeX text rendering when `latex` is installed, and matplotlib's mathtext otherwise.

Notes. The selection model is fitted on the hosts the simulations use (quality rule 2 applied to detected and undetected
hosts alike). Hosts detected with rotation periods below 1 d are left out of the fit, as in the amplitude test, but stay in
the simulated host list, because the simulations do not model the period; removing them changes the slope by at most 0.02.

## Data

`data/` holds small tables derived from public catalogs, so no download is needed to reproduce the results.

| File or directory | Content | Source, and how to rebuild |
|---|---|---|
| `data/gaia/` | DR4 orbits and dark-companion validation, host parameters, DR4 to DR3 identifiers | *Gaia* DR4 archive; `code/01_query_gaia.py` with `queries/*.adql` (needs an archive login) |
| `data/tars/` | TARS rows of the hosts and of SOCat hosts, field rotators (reference stars), a 2% sample of searched field stars, per-sector periods of the hosts | TARS tables 2 and 4 (Boyle, Bouma & Mann 2026), https://doi.org/10.5281/zenodo.19917941 (table 4 is 13 GB); `code/02_extract_tars.py` |
| `data/tars/excluded_from_field.csv` | TIC identifiers of the hosts and of known transiting-planet hosts, kept out of the field-star samples | input of `code/02_extract_tars.py` |
| `data/sample.csv` | one row per DR4 orbit, with host parameters, TARS period and amplitude, amplitude residual | `code/03_build_sample.py` from `data/gaia/` and `data/tars/` |
| `data/selection/detection_threshold.json` | TESS detection threshold of the simulations | `code/04_detection_threshold.py` (`--check` compares with the shipped file) |
| `data/selection/draws/`, `settings.json` | posterior draws of the selection model for each group and amplitude exponent, and the fit settings | `code/selection_model/fit_selection.py` |
| `data/wide_binaries/` | flag for hosts in resolved wide binaries | El-Badry, Rix & Heintz (2021), https://zenodo.org/record/4435257 (1.4 GB); `code/05_wide_binaries.py` |
| `data/socat/stellarobliquity.csv` | stellar-obliquity catalog SOCat, version of 2026 November 24, for the test of the TARS periods | https://www.stellarobliquity.com |

The field-star sample of `02_extract_tars.py` is deterministic (TIC identifier modulo 50), so a rebuild gives the same tables.
`SHA256SUMS` lists the checksums of all files.

## Licence

MIT (see `LICENSE`). The derived tables keep the terms of the catalogs they come from.
