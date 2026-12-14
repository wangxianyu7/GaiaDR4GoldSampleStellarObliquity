"""Effect of wrong TARS periods on the amplitude slope (Appendix B).

A fraction of the hosts gets its period multiplied or divided by two, the amplitude residuals are rebuilt with the same
field-star matching as code/03_build_sample.py, and the Theil-Sen slope is recomputed; 3000 realizations.
Case: 30% of the giant-planet hosts get a period error at random (either direction).  Also compares, from the TARS per-sector
periods, how well the adopted periods of hosts with face-on orbits (i < 45 deg) are supported, and gives the slope of the hosts
below q = 0.1 whose sector periods agree. Writes outputs/period_errors.json.  Run from the top-level directory:  python code/18_period_errors.py"""
import numpy as np
import pandas as pd
from scipy.spatial import cKDTree

from common import DATA, amplitude_hosts, groups, load_sample, save_json, theil_sen

N_REAL = 3000      # the median change is stable to about 0.005 with this many realizations
UNITS = np.array([100.0, 0.05, 0.3])     # Teff (K), log P (dex), T mag, as in code/03_build_sample.py

field = pd.read_parquet(DATA / 'tars' / 'tars_field_rotators.parquet')
field = field[(field.ruwe < 1.25) & (~field.flag_multiple_periods.astype(bool))]
tree = cKDTree(np.column_stack([field.teff, np.log10(field.adopted_period), field.Tmag]) / UNITS)
field_log_amp = np.log10(field.median_amplitude.values)


def residuals(h, log_p):
    """Amplitude residuals against the 64 nearest TARS field rotators, matched as in code/03_build_sample.py.

    Parameters
    ----------
    h : DataFrame
        Amplitude-test hosts, with columns tars_teff (K), tars_Tmag (mag) and amp_pct (TARS median amplitude, percent).
    log_p : ndarray, shape (len(h),)
        log10 rotation period of each host, in days (possibly altered).

    Returns
    -------
    ndarray, shape (len(h),)
        log10 host amplitude minus median log10 amplitude of the matched field stars, in dex.
    """
    points = np.column_stack([h.tars_teff, log_p, h.tars_Tmag]) / UNITS
    neighbours = tree.query(points, k=64)[1]
    return np.log10(h.amp_pct.values) - np.median(field_log_amp[neighbours], axis=1)


def random_error_slopes(h, fraction, rng):
    """Theil-Sen slopes after a random fraction of the hosts get their period multiplied or divided by two.

    Parameters
    ----------
    h : DataFrame
        Amplitude-test hosts, with columns log_sin_i, prot (d) and the columns used by residuals.
    fraction : float
        Probability that a host's period is wrong (0.30 in Appendix B).
    rng : numpy.random.Generator
        Random generator.

    Returns
    -------
    ndarray, shape (N_REAL,)
        Slopes of the rebuilt amplitude residual (dex) against log10 sin i.
    """
    x = h.log_sin_i.values
    log_p = np.log10(h.prot.values)
    slopes = []
    for _ in range(N_REAL):
        wrong = rng.random(len(h)) < fraction
        shift = np.where(rng.random(len(h)) < 0.5, np.log10(2), -np.log10(2))
        slopes.append(theil_sen(x, residuals(h, log_p + np.where(wrong, shift, 0.0))))
    return np.array(slopes)


G = groups(load_sample())
rng = np.random.default_rng(3)
results = {}
h = amplitude_hosts(G['giant_planets'])
base = theil_sen(h.log_sin_i.values, residuals(h, np.log10(h.prot.values)))
s = random_error_slopes(h, 0.30, rng)
results['giant_planets'] = {'slope': base, 'random_0.30': {'median': float(np.median(s)), 'p16': float(np.percentile(s, 16)),
                                                           'p84': float(np.percentile(s, 84)), 'change': float(np.median(s) - base)}}
print('giant planets: slope %.3f | 30%% random period errors: slope %.3f (68%% %.3f-%.3f), change %+.3f' % (
    base, np.median(s), *np.percentile(s, [16, 84]), np.median(s) - base))
# --- are the adopted periods of the hosts with face-on orbits as well supported as the others?  (TARS per-sector periods)
from scipy.stats import fisher_exact
from common import permutation_test, strata_of

sectors = pd.read_csv(DATA / 'tars' / 'tars_t2_host_sectors.csv').drop_duplicates('dr3_source_id').set_index('dr3_source_id')
id_map = pd.read_csv(DATA / 'tars' / 'id_map.csv').set_index('source_id').dr3_source_id


def numbers(text):
    """Parse a comma-separated list of numbers from the TARS sector table, dropping blanks and 'nan'.

    Parameters
    ----------
    text : str or float
        Cell such as '3.2,3.1,nan'.

    Returns
    -------
    ndarray of float
        The parsed values (empty if none).
    """
    return np.array([float(v) for v in str(text).split(',') if v not in ('', 'nan')])


support = {}
for key in ('giant_planets', 'q_below_0.1'):
    h = amplitude_hosts(G[key])
    rows = sectors.loc[id_map.loc[h.source_id.values].values]
    disagree = rows.flag_multiple_periods.astype(bool).values               # a sector period more than 10% off
    n_sectors = np.array([len(numbers(v)) for v in rows.sector_periods])
    decisive = np.array([len(numbers(a)) > 0 and np.all(np.maximum(numbers(a), numbers(b)) > 0.9) for a, b in zip(rows.sector_match_probs, rows.sector_harmonic_probs)])
    face_on = h.inc_folded.values < 45
    out = {'n_face_on': int(face_on.sum()), 'n_other': int((~face_on).sum())}
    if key == 'giant_planets':
        # are the periods of the hosts with face-on orbits as well supported as the others? (Appendix B)
        for name, flag in (('disagree', disagree), ('decisive', decisive)):
            table = [[int(flag[face_on].sum()), int((~flag[face_on]).sum())], [int(flag[~face_on].sum()), int((~flag[~face_on]).sum())]]
            out[name] = {'face_on': float(flag[face_on].mean()), 'other': float(flag[~face_on].mean()), 'p': float(fisher_exact(table)[1])}
        print('%-14s face-on %d, others %d | sector periods disagree %.0f%% vs %.0f%% (p %.2f) | all sectors classified with probability > 0.9: %.0f%% vs %.0f%% (p %.2f)' % (
            key, out['n_face_on'], out['n_other'], 100 * out['disagree']['face_on'], 100 * out['disagree']['other'], out['disagree']['p'],
            100 * out['decisive']['face_on'], 100 * out['decisive']['other'], out['decisive']['p']))
    else:
        # slope of the hosts whose sector periods agree (at least two sectors, none more than 10% off)
        sub = h[(n_sectors >= 2) & ~disagree].reset_index(drop=True)
        r = permutation_test(sub.log_sin_i.values, sub.amp_resid.values, strata_of(sub.significance.values), n_perm=1_000_000, seed=180 + len('consistent'))
        r.update(N_amp=int(len(sub)), n_face_on=int((sub.inc_folded < 45).sum()))
        out['slope_consistent'] = r
        print('%-14s hosts with consistent sector periods: n %3d (%d face-on) | %.2f +/- %.2f | %.2f sigma' % (key, r['N_amp'], r['n_face_on'], r['slope'], r['perm_sd'], r['sigma']))
    support[key] = out
results['period_support'] = support

save_json('period_errors.json', results)
print('written outputs/period_errors.json')
