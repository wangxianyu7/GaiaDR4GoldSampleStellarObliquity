# Gaia DR4 gold-sample stellar obliquity: code and data

Code and data for the analysis of rotational modulation from the TESS All-Sky Rotation Survey (TARS) of the hosts of
*Gaia* DR4 gold-sample companions, as a function of the orbital inclination.

## Read

The notebooks in `notebooks/` are saved with their outputs, so they can be read on GitHub without running anything.

* `notebooks/walkthrough.ipynb` follows the analysis from the sample to the obliquity dispersions, in the order of the paper.
  The core steps (the amplitude residual, the Theil–Sen slope with its permutation test, and one simulated sample) are written
  out in plain numpy and checked against the scripts.
* `notebooks/forward_model.ipynb` collects the forward model of Section 3.3 (Figure 2) in one place: Fisher obliquities, the
  stellar inclination, the amplitude and selection model, one simulated sample, the slope versus dispersion, and the posterior
  of the dispersion. It runs from `data/` alone in about a minute and, with `outputs/`, reproduces Table 1.
* `notebooks/sc_comparison.ipynb` reproduces, step by step, the detection-ratio test of Sagynbayeva & Casey (2026,
  [arXiv:2612.22823](https://arxiv.org/abs/2612.22823); method and credit theirs) on their 928,433 *Gaia* DR4 binaries, and applies
  it to K dwarfs in two bins of mass ratio.

## Method map

The analysis in one picture. Each box names the section of the Letter and the script that does the step; follow the arrows
from the data to the numbers in the abstract.

```mermaid
flowchart TD
    A["Gaia DR4 gold sample<br/>1800 dark companions, orbital inclination i<br/><i>Sec 2.1</i> · 01_query_gaia.py"] --> C
    B["TESS All-Sky Rotation Survey (TARS)<br/>rotation period and modulation amplitude<br/><i>Sec 2.2</i> · 02_extract_tars.py"] --> C
    C["Cross-match, drop 231 wide binaries, quality cuts<br/>301 hosts: 148 GP · 64 BD · 89 SC<br/><i>Sec 2.2</i> · 03_build_sample.py, common.py"] --> D
    D["Amplitude residual = log amplitude of host<br/>minus median of 64 matched field rotators<br/>(Teff, rotation period, T mag)<br/><i>Sec 3.1</i> · common.py"] --> E
    E["Theil–Sen slope of residual vs log sin i<br/>aligned spins: slope ≈ β · isotropic: slope = 0<br/><i>Sec 3.1</i> · 10_slopes.py"] --> F
    F["Significance: shuffle i within bins of orbit significance<br/>10⁶ permutations<br/><i>Sec 3.2, App C</i> · common.py, 10_slopes.py"] --> G
    F --> K
    S["Selection model: activity (logistic in v_tan)<br/>+ detection threshold in T mag, fitted per group<br/><i>Sec 3.3, App D</i> · selection_model/fit_selection.py"] --> H
    H["Forward model: Fisher obliquities of width σ,<br/>5000 simulated samples per σ, measured like the data<br/><i>Sec 3.3, App D</i> · 12_simulate_slopes.py"] --> I
    G["Result 1 · q < 0.1: slope 0.66, 4.4σ<br/><i>Sec 4.1, Table 1</i>"] --> I
    I["Result 2 · dispersion 15 (+7/−8)°, 95% < 27°<br/><i>Sec 4.2, Table 1</i> · 13_dispersion.py"]
    K["Result 3 · SC slope 0.06, contrast 2.3σ<br/>(group-label permutation)<br/><i>Sec 4.3</i> · 19_adjustment_check.py, 36_contrast_validation.py"]
    G --> R
    K --> R
    I --> R
    R["Robustness: 38 alternative analyses, field-star controls,<br/>detection-coupled models, Gaia epoch photometry<br/><i>App B, Table B1, Fig B1, App E</i> · 33–37, 31_gaia_epoch.py"]
```

**Where each headline number comes from**

| Number in the Letter | Where | Script | Output (key) |
|---|---|---|---|
| Slope 0.66 ± 0.15, 4.4σ below q = 0.1 (GP 3.1σ, BD 2.8σ) | Abstract, Sec 4.1, Table 1 | `code/10_slopes.py` | `outputs/slopes.json` |
| Obliquity dispersion 15 (+7/−8)°, 95% upper limit 27° | Abstract, Sec 4.2, Table 1 | `code/13_dispersion.py` | `outputs/dispersion.json` |
| SC slope 0.06 ± 0.17, contrast 0.60 ± 0.28 (2.3σ) | Abstract, Sec 4.3 | `code/19_adjustment_check.py` | `outputs/adjustment.json` (`difference_q01`) |
| Bootstrap 99.3%, stratified contrast 2.1σ | Sec 4.3 | `code/36_contrast_validation.py` | `outputs/contrast_validation.json` |
| Rotation detected in 36% vs 23% of hosts above/below 60° | Sec 4.1 | `code/30_detection_vs_inclination.py` | `outputs/detection_vs_inclination.json` |
| Upper limits 34° and 47° with detection depending on i | Sec 4.2, App B.3 | `code/35_detection_coupling.py` | `outputs/detection_coupling.json` |
| Gaia epoch photometry slopes (GP 0.81, SC −0.03) | Abstract, Sec 4.3, App E | `code/31_gaia_epoch.py` | `outputs/gaia_epoch.json` |
| 38 alternative analyses (Table B1) | App B | `code/33_bias_tests.py`, `code/34_table_bias.py` | `outputs/bias_tests.json`, `outputs/table_bias.tex` |
| Tidal realignment > 10¹⁶ yr, expected 3σ for a doubled sample | Sec 5.2, Sec 6 | `code/38_physics_numbers.py` | `outputs/physics_numbers.json` |
| Sagynbayeva & Casey (2026) statistic reproduced (0.845 vs their 0.863); among K dwarfs 0.88 at q < 0.5 vs 0.63 at q ≥ 0.5 | comparison with arXiv:2612.22823 | `code/44_sc_comparison.py` | `outputs/sc_comparison.json` |

**Figures and tables**

| Item | Script | Output |
|---|---|---|
| Figure 1 (amplitude residual vs inclination, three groups) | `code/15_figure1.py` | `outputs/fig_amplitude_cjbd.pdf` |
| Figure 2 (graphical model of the forward model) | `code/40_figure_model.py` | `outputs/fig_model.pdf` |
| Figure 3 (slope vs mass ratio, dispersion posteriors) | `code/17_figure2.py` | `outputs/fig_slope_vs_q.pdf` |
| Table 1 (slopes, significances, dispersions) | `code/10_slopes.py`, `code/13_dispersion.py` | `outputs/slopes.json`, `outputs/dispersion.json` |
| Figure A1 (sample properties) | `code/22_sample_properties.py --cdf` | `outputs/fig_sample_properties_cdf.pdf` |
| Figure B1 (dispersion under model choices) | `code/37_figure_b1.py` | `outputs/fig_dispersion_dependence.pdf` |
| Table B1 (robustness) | `code/33_bias_tests.py`, `code/34_table_bias.py` | `outputs/table_bias.tex` |

To see these steps run on the real data in a few minutes, open [`notebooks/walkthrough.ipynb`](notebooks/walkthrough.ipynb);
for the forward model alone, [`notebooks/forward_model.ipynb`](notebooks/forward_model.ipynb).

## Comparison with Sagynbayeva & Casey (2026)

S. Sagynbayeva & A. R. Casey, "Starspots reveal spin-orbit alignment in binaries" ([arXiv:2612.22823](https://arxiv.org/abs/2612.22823)),
introduced a different test of spin–orbit alignment with *Gaia* DR4: among about 9 × 10⁵ astrometric binaries, they compare how
often hosts in face-on and edge-on orbits are detected as spotted rotational variables in the DR4 rotation-modulation
catalogue, relative to peers of the same colour, magnitude, parallax and orbit significance. The method, the sample and all
definitions are theirs, and the credit for them is theirs. Our Letter uses a different approach (the Theil–Sen slope of TESS
amplitude residuals against orbital inclination, translated into an obliquity dispersion with a forward model).

`notebooks/sc_comparison.ipynb` walks through it step by step. `code/43_fetch_sc_sample.py` and `code/44_sc_comparison.py` reproduce their analysis exactly (928,433 hosts and 34,946 variable
hosts, as in their paper; detection ratio 0.845 against their 0.863), and then apply their statistic to K dwarfs in two bins
of mass ratio (q from `nss_masses`): 0.88 for q < 0.5 and 0.63 for q ≥ 0.5.

## Review

Independent checks are welcome, including AI-assisted reviews. `REVIEW_PROMPT.md` gives a ready-to-use prompt; please post
reports as an issue with the *AI-assisted review* template.

## Reproduce

    bash run_all.sh          # from the repository root; 2 h 20 min on a Mac mini (Apple M6, 12 cores, 16 GB, macOS 27) with 9 worker processes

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
| `data/tars/field_rotator_positions.parquet` | sky positions of the TARS field rotators, for the sky-matched controls of Table B1 | TARS table 2, written once by `code/33_bias_tests.py` |
| `data/gaia_sc/sc_hosts.parquet` | the 928,433 Gaia DR4 binaries of Sagynbayeva & Casey (2026): orbit, colour, G, Gaia rotation-modulation period and amplitude, nss_masses | *Gaia* DR4 archive (anonymous TAP, about 20 min); `code/43_fetch_sc_sample.py` |
| `data/wide_binaries/` | flag for hosts in resolved wide binaries | El-Badry, Rix & Heintz (2021), https://zenodo.org/record/4435257 (1.4 GB); `code/05_wide_binaries.py` |

The field-star sample of `02_extract_tars.py` is deterministic (TIC identifier modulo 50), so a rebuild gives the same tables.
`SHA256SUMS` lists the checksums of all files.

## Licence

MIT (see `LICENSE`). The derived tables keep the terms of the catalogs they come from.
