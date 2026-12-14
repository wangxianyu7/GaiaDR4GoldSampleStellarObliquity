"""Step 3. Build ../data/sample.csv, the table every number of the Letter starts from: one row per orbit of our
extract of the Gaia DR4 dark-companion table, with the TARS rotation measurements of the host.

Inputs: ../data/gaia/*.csv (step 1) and ../data/tars/* (step 2). Usage: python 03_build_sample.py [output file]"""
import sys
from pathlib import Path

import astropy.units as u
import numpy as np
import pandas as pd
from astropy.coordinates import SkyCoord
from scipy.spatial import cKDTree

HERE = Path(__file__).resolve().parent
GAIA_DIR = HERE.parent / 'data' / 'gaia'
TARS_DIR = HERE.parent / 'data' / 'tars'
OUTPUT = Path(sys.argv[1]) if len(sys.argv) > 1 else HERE.parent / 'data' / 'sample.csv'

MJ_PER_MSUN = 1047.57
N_COMPARISON_STARS = 64
MATCHING_UNITS = np.array([100.0, 0.05, 0.3])        # K in Teff, dex in rotation period, mag in TESS magnitude


def is_true(column):
    """Parse a column of booleans stored as text.

    Parameters
    ----------
    column : pandas.Series
        Values such as True, 'True' or 'true'.

    Returns
    -------
    pandas.Series of bool
        True where the lower-cased string equals 'true'. Missing values give False.
    """
    return column.astype(str).str.lower().eq('true')


# ---- Gaia: orbits from the main and the supplementary table ----
sample = pd.concat([pd.read_csv(GAIA_DIR / 'gaia_orbits_main.csv'), pd.read_csv(GAIA_DIR / 'gaia_orbits_supp.csv')], ignore_index=True)
assert sample.source_id.is_unique
sample['gold'] = is_true(sample.gold_sample)
sample['strict'] = is_true(sample.strict_sample)
sample['dist'] = 1000 / sample.parallax

# ---- quality gate of the spectroscopic metallicity used by the gold sample (Gaia Collaboration 2026, Table 16) ----
# Teff >= 3750 K, a finite calibrated [M/H], flag characters 3-11 in {0, 1}, characters 0-2 and 12 in {0, 1, 9}
spectro = pd.read_csv(GAIA_DIR / 'gaia_gspspec_flags.csv', dtype={'flags_gspspec': str}).drop_duplicates('source_id').set_index('source_id')
flags = sample.source_id.map(spectro.flags_gspspec).fillna('').astype(str)
gate = (sample.source_id.map(spectro.teff_gspspec) >= 3750) & np.isfinite(sample.source_id.map(spectro.mh_gspspec_calib)) & (flags.str.len() >= 13)
for position in (3, 4, 5, 6, 7, 8, 9, 10, 11):
    gate &= flags.str[position].isin(['0', '1'])
for position in (0, 1, 2, 12):
    gate &= flags.str[position].isin(['0', '1', '9'])
sample['mh_gate'] = gate.values

# ---- quantities derived from the orbit ----
sample['sin_i'] = np.abs(np.sin(np.deg2rad(sample.inclination)))
sample['log_sin_i'] = np.log10(sample.sin_i.clip(1e-3, 1))
sample['inc_folded'] = np.rad2deg(np.arcsin(sample.sin_i.clip(0, 1)))
sample['lsig'] = np.log10(sample.significance)
sample['lP'] = np.log10(sample.period)
sample['q'] = sample.m2_dark / MJ_PER_MSUN / sample.m1_g_rp_eem
sample['win'] = sample.strict & (sample.p_dark >= 0.9) & (sample.period >= 300) & (sample.period < 3000) & (sample.dist < 200)
sample['ecl_lat'] = SkyCoord(sample.ra.values * u.deg, sample.dec.values * u.deg).barycentricmeanecliptic.lat.deg
# tangential velocity from the proper motion of the orbital solution (the gaia_source value is empty for ~11% of the gold hosts)
sample['vtan'] = 4.74047 * np.hypot(sample.orb_pmra, sample.orb_pmdec) / sample.parallax
sample['gaia_source_pm_missing'] = sample.pmra.isna()

# ---- host parameters, DR3 identifier ----
sample = sample.merge(pd.read_csv(GAIA_DIR / 'gaia_astrophys.csv').drop_duplicates('source_id'), on='source_id', how='left')
id_map = pd.read_csv(TARS_DIR / 'id_map.csv')
id_map = id_map[['source_id', 'dr3_source_id', 'same', 'pm', 'n_dr3_candidates']].rename(columns={'same': 'dr3_id_same', 'pm': 'dr3_probable_match'})
sample = sample.merge(id_map, on='source_id', how='left')
assert sample.dr3_source_id.notna().all()

# ---- TARS: was the host searched, was a rotation period detected ----
searched = pd.read_csv(TARS_DIR / 'tars_t4_perstar.csv').drop_duplicates('dr3_source_id')
sample = sample.merge(searched, on='dr3_source_id', how='left')
sample['searched'] = sample.tess_nsec.notna()

rotators = pd.read_csv(TARS_DIR / 'tars_t2_hosts.csv')
rotators = rotators[rotators.dr3_source_id.isin(sample.dr3_source_id)].drop_duplicates('dr3_source_id')
rotators = rotators.rename(columns={'adopted_period': 'prot', 'median_amplitude': 'amp_pct', 'teff': 'tars_teff', 'Tmag': 'tars_Tmag', 'ruwe': 'tars_ruwe'})
rotators = rotators[['dr3_source_id', 'prot', 'amp_pct', 'tars_teff', 'tars_Tmag', 'n_secs', 'flag_possible_binary', 'flag_doubled_period',
                     'flag_multiple_periods', 'final_n_contams']]
sample = sample.merge(rotators, on='dr3_source_id', how='left')
sample['rot_detected'] = sample.prot.notna().astype(int)
assert not ((sample.rot_detected == 1) & (~sample.searched)).any()

# ---- amplitude residual: log amplitude minus the median of the 64 most similar field rotators ----
field = pd.read_parquet(TARS_DIR / 'tars_field_rotators.parquet')
field = field[(field.ruwe < 1.25) & (~field.flag_multiple_periods.astype(bool))]
field_points = np.column_stack([field.teff, np.log10(field.adopted_period), field.Tmag]) / MATCHING_UNITS
field_log_amp = np.log10(field.median_amplitude.values)

sample['log_amp'] = np.log10(sample.amp_pct.where(sample.amp_pct > 0))
sample['log_prot'] = np.log10(sample.prot)
usable = (sample.rot_detected == 1) & sample.tars_teff.between(3500, 6500) & sample.log_amp.notna() & sample.tars_Tmag.notna() & sample.prot.between(0.3, 40)
host_points = np.column_stack([sample.tars_teff[usable], sample.log_prot[usable], sample.tars_Tmag[usable]]) / MATCHING_UNITS
_, neighbours = cKDTree(field_points).query(host_points, k=N_COMPARISON_STARS)
sample['amp_resid'] = np.nan
sample.loc[usable, 'amp_resid'] = sample.loc[usable, 'log_amp'].values - np.median(field_log_amp[neighbours], axis=1)

sample.to_csv(OUTPUT, index=False)
print('written %s: %d orbits, %d hosts searched by TARS, %d with a rotation period, %d with an amplitude residual' % (
    OUTPUT, len(sample), int(sample.searched.sum()), int(sample.rot_detected.sum()), int(sample.amp_resid.notna().sum())))
