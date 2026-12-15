"""Appendix E and Section 4.3: Gaia DR4 G-band epoch photometry as an amplitude measured independently of TESS.

Sample: all 1800 gold hosts below 120 MJ except members of resolved wide binaries (searched by TARS or not); effective
temperatures from Gaia GSP-Spec (teff_gspspec_calib), so that the test uses Gaia data only.
Metric: log10 rms of the G-band relative flux of each host (flux / median), clipped at 5 x 1.4826 MAD, hosts with >= 20 epochs.
Validation (no inclinations, hosts searched by TARS only): metric of hosts with and without a TARS period at fixed G, and its correlation with the TARS
amplitude; Ca II triplet activity index (residual of a linear fit on Teff) against the metric and against log sin i.
Test: in each group, the half of the hosts with the highest activity residual; metric regressed linearly on Teff, G, BP-RP
within that half; Theil-Sen slope on log10 sin i; stratified permutation (1e6). The brown dwarfs are split at the boundary
of the two brown-dwarf bins of Figure 2. Also: the 20-60% most active, all hosts, and the raw TESS slope of the lower
giant-planet bin of Figure 2.
Writes outputs/gaia_epoch.json. Run from the top-level directory:  python code/31_gaia_epoch.py
"""
import numpy as np
import pandas as pd
from scipy.stats import spearmanr

from common import DATA, Q_GP, Q_STARS, amplitude_hosts, gold_all, groups, permutation_test, save_json, strata_of, theil_sen, wide_binary_ids

N_PERM = 1_000_000
TEFF = 'teff_gspspec_calib'
MIN_EPOCHS = 20


def residual(y, columns):
    """Residual of y after a linear least-squares fit on an intercept and the given columns.

    Parameters
    ----------
    y : ndarray, shape (n,)
        Variable to residualise, e.g. the Gaia metric (log10 rms, dex) or the Ca II activity index.
    columns : list of ndarray, each shape (n,)
        Regressors, e.g. Teff (K), G (mag) and BP-RP (mag).

    Returns
    -------
    ndarray, shape (n,)
        y minus its fitted value, in the units of y.
    """
    design = np.column_stack([np.ones(len(y))] + list(columns))
    return y - design @ np.linalg.lstsq(design, y, rcond=None)[0]


phot = pd.read_parquet(DATA / 'gaia_epoch' / 'epoch_photometry_g_hosts.parquet').dropna(subset=['g_flux', 'g_obs_time'])
rows = []
for source_id, x in phot.groupby('source_id'):
    flux = x.g_flux.values / np.median(x.g_flux.values)
    mad = 1.4826 * np.median(np.abs(flux - 1))
    kept = np.abs(flux - 1) < 5 * mad
    if kept.sum() >= MIN_EPOCHS:
        t = x.g_obs_time.values[kept]
        rows.append({'source_id': source_id, 'n_epochs': int(kept.sum()), 'baseline_yr': (t.max() - t.min()) / 365.25,
                     'gaia_metric': np.log10(np.std(flux[kept]))})
metric_table = pd.DataFrame(rows)
wide = wide_binary_ids()
sample = gold_all().drop_duplicates('source_id').merge(metric_table, on='source_id')
sample = sample[~sample.source_id.isin(wide)]
metric = sample.set_index('source_id').gaia_metric
out = {'n_gold': int(len(gold_all())), 'n_wide': int(gold_all().source_id.isin(wide).sum()), 'n_hosts': len(sample), 'median_epochs': float(sample.n_epochs.median()), 'median_baseline_yr': float(sample.baseline_yr.median())}

# validation against TARS
g = sample[sample.searched].dropna(subset=['phot_g_mean_mag'])
detected = (g.rot_detected == 1).values
r = residual(g.gaia_metric.values, [g.phot_g_mean_mag.values])
out['detected_minus_undetected_dex'] = float(np.median(r[detected]) - np.median(r[~detected]))
d = g[detected & (g.amp_pct > 0)]
out['spearman_tars_amplitude'] = float(spearmanr(residual(d.gaia_metric.values, [d.phot_g_mean_mag.values]),
                                                 residual(np.log10(d.amp_pct.values), [d.phot_g_mean_mag.values]))[0])

# activity index
act = pd.read_csv(DATA / 'gaia_epoch' / 'ca_irt_activity_hosts.csv', dtype={'source_id': 'int64'}).dropna(subset=['activityindex'])
act = act.merge(gold_all().drop_duplicates('source_id')[['source_id', TEFF]], on='source_id').dropna(subset=[TEFF])
act = act[~act.source_id.isin(wide)]
act['activity'] = residual(act.activityindex.values, [act[TEFF].values])
A = act.set_index('source_id').activity
m = sample[sample.source_id.isin(A.index)]
out['spearman_activity_metric'] = float(spearmanr(A.loc[m.source_id.values], m.gaia_metric)[0])
inactive = m[m.searched.values & (m.rot_detected != 1).values & (A.loc[m.source_id.values].values < A.median())]
out['floor_mmag'] = float(1086 * np.median(10 ** inactive.gaia_metric))

G = {'giant_planets': sample[sample.q < Q_GP], 'brown_dwarfs': sample[(sample.q >= Q_GP) & (sample.q < Q_STARS)],
     'q_below_0.1': sample[sample.q < Q_STARS], 'stellar_companions': sample[sample.q >= Q_STARS]}
TESS_GROUPS = groups()
out['spearman_activity_log_sin_i'] = {}
for key in ('giant_planets', 'brown_dwarfs', 'stellar_companions'):
    h = G[key].merge(act[['source_id', 'activity']], on='source_id')
    out['spearman_activity_log_sin_i'][key] = float(spearmanr(h.log_sin_i, h.activity)[0])
out['max_abs_spearman_activity_log_sin_i'] = max(abs(v) for v in out['spearman_activity_log_sin_i'].values())

# boundary between the two brown-dwarf bins of Figure 2
lower_bd, upper_bd = np.array_split(amplitude_hosts(TESS_GROUPS['brown_dwarfs']).sort_values('q'), 2)
q_split = float(lower_bd.q.max())
out['brown_dwarf_split_q'] = q_split


def hosts_with_activity(key):
    """Hosts of one group with a Gaia metric, an activity index and complete covariates.

    Parameters
    ----------
    key : str
        Group key of G, e.g. 'giant_planets'.

    Returns
    -------
    DataFrame
        Copy of the group rows with an added column activity (Ca II triplet index residual on Teff).
    """
    h = G[key]
    h = h[h.source_id.isin(metric.index) & h.source_id.isin(A.index)].dropna(subset=[TEFF, 'phot_g_mean_mag', 'bp_rp', 'log_sin_i', 'significance']).copy()
    h['activity'] = A.loc[h.source_id.values].values
    return h


def slope(h):
    """Stratified permutation test of the Gaia metric against log10 sin i, after regressing out Teff, G and BP-RP.

    Parameters
    ----------
    h : DataFrame
        Hosts with columns source_id, teff_gspspec_calib (K), phot_g_mean_mag, bp_rp, log_sin_i and significance.

    Returns
    -------
    dict
        n, slope (dex per dex of sin i), sd (permutation sd), sigma (equivalent Gaussian) and p (one-sided).
    """
    res = residual(metric.loc[h.source_id.values].values, [h[TEFF].values, h.phot_g_mean_mag.values, h.bp_rp.values])
    t = permutation_test(h.log_sin_i.values, res, strata_of(h.significance.values), n_perm=N_PERM, seed=0)
    return {'n': int(len(h)), 'slope': t['slope'], 'sd': t['perm_sd'], 'sigma': t['sigma'], 'p': t['p']}


def most_active(top):
    """Gaia-metric slope for the most active fraction of each group (Appendix E).

    The regression on Teff, G and BP-RP is done inside the selection. For the brown dwarfs it is done inside the
    selected brown dwarfs, which are then split at q_split (the boundary of the two brown-dwarf bins of Figure 2).

    Parameters
    ----------
    top : float
        Fraction of hosts kept, ranked by activity (0.5 = most active half).

    Returns
    -------
    dict
        Keyed by 'giant_planets', 'brown_dwarfs_low_q', 'brown_dwarfs_high_q', 'stellar_companions'. Each value holds
        n, slope (dex per dex of sin i), sd, sigma, p, q_min and q_max.
    """
    result = {}
    for key in ('giant_planets', 'brown_dwarfs', 'stellar_companions'):
        h = hosts_with_activity(key)
        h = h[h.activity > h.activity.quantile(1 - top)].copy()
        h['res'] = residual(metric.loc[h.source_id.values].values, [h[TEFF].values, h.phot_g_mean_mag.values, h.bp_rp.values])
        parts = {key: h} if key != 'brown_dwarfs' else {'brown_dwarfs_low_q': h[h.q <= q_split], 'brown_dwarfs_high_q': h[h.q > q_split]}
        for name, b in parts.items():
            t = permutation_test(b.log_sin_i.values, b.res.values, strata_of(b.significance.values), n_perm=N_PERM, seed=0)
            result[name] = {'n': int(len(b)), 'slope': t['slope'], 'sd': t['perm_sd'], 'sigma': t['sigma'], 'p': t['p'],
                            'q_min': float(b.q.min()), 'q_max': float(b.q.max())}
    return result


out['most_active_half'] = most_active(0.5)
out['most_active_scan'] = {'%d' % round(100 * top): most_active(top) for top in (0.2, 0.3, 0.4, 0.6)}
out['all_hosts'] = {key: slope(G[key][G[key].source_id.isin(metric.index)].dropna(subset=[TEFF, 'phot_g_mean_mag', 'bp_rp', 'log_sin_i', 'significance']))
                    for key in ('giant_planets', 'brown_dwarfs', 'q_below_0.1', 'stellar_companions')}
# the two brown-dwarf bins without the activity cut: regression on all brown dwarfs, then split at q_split (Appendix E)
bd = G['brown_dwarfs'][G['brown_dwarfs'].source_id.isin(metric.index)].dropna(subset=[TEFF, 'phot_g_mean_mag', 'bp_rp', 'log_sin_i', 'significance']).copy()
bd['res'] = residual(metric.loc[bd.source_id.values].values, [bd[TEFF].values, bd.phot_g_mean_mag.values, bd.bp_rp.values])
for name, b in (('brown_dwarfs_low_q', bd[bd.q <= q_split]), ('brown_dwarfs_high_q', bd[bd.q > q_split])):
    t = permutation_test(b.log_sin_i.values, b.res.values, strata_of(b.significance.values), n_perm=N_PERM, seed=0)
    out['all_hosts'][name] = {'n': int(len(b)), 'slope': t['slope'], 'sd': t['perm_sd'], 'sigma': t['sigma'], 'p': t['p']}
lower_gp = np.array_split(amplitude_hosts(TESS_GROUPS['giant_planets']).sort_values('q'), 2)[0]
out['lower_giant_planet_bin'] = {'q_max': float(lower_gp.q.max()), 'tess_raw_slope': theil_sen(lower_gp.log_sin_i, lower_gp.log_amp),
                                 'tess_residual_slope': theil_sen(lower_gp.log_sin_i, lower_gp.amp_resid)}
save_json('gaia_epoch.json', out)

print('gold %d - wide %d -> hosts %d | epochs %d | baseline %.1f yr | detected - undetected %+.2f dex | rho(TARS amp) %.2f | floor %.1f mmag | rho(activity, metric) %.2f | max |rho(activity, log sin i)| %.2f' % (
    out['n_gold'], out['n_wide'], out['n_hosts'], out['median_epochs'], out['median_baseline_yr'], out['detected_minus_undetected_dex'], out['spearman_tars_amplitude'],
    out['floor_mmag'], out['spearman_activity_metric'], out['max_abs_spearman_activity_log_sin_i']))
for name, v in out['most_active_half'].items():
    print('most active half  %-22s N %3d | %+.2f +/- %.2f (%.1f sigma) | q %.4f-%.4f' % (name, v['n'], v['slope'], v['sd'], v['sigma'], v['q_min'], v['q_max']))
for top, res in out['most_active_scan'].items():
    print('most active %s%%: ' % top + ' | '.join('%s %+.2f' % (k, v['slope']) for k, v in res.items()))
for key, v in out['all_hosts'].items():
    print('all hosts %-20s N %3d | %+.2f +/- %.2f (%.1f sigma)' % (key, v['n'], v['slope'], v['sd'], v['sigma']))
print('lower giant-planet bin (q < %.4f): TESS raw %.2f, residual %.2f' % (out['lower_giant_planet_bin']['q_max'], out['lower_giant_planet_bin']['tess_raw_slope'], out['lower_giant_planet_bin']['tess_residual_slope']))
