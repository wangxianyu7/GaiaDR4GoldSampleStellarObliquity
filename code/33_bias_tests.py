"""Sensitivity of the amplitude slopes to the analysis method, the observations, and the host sample (journal version, Table B1).

Every row recomputes, under one change, the Theil-Sen amplitude slope with the stratified permutation test of Table 1 for the giant
planets, the brown dwarfs, both together (q < 0.1), and the stellar companions. The contrasts q<0.1 minus SC and BD minus SC are
tested as in Section 4.3, by permuting the group labels of the pooled hosts (N_LABEL permutations): the standard deviation of that
null and the one-sided p. Subsamples are defined by the medians of all 301 amplitude-test hosts or by values used elsewhere in the
Letter, and every computed row is reported. The last block gives field-star controls (expected slope zero), and a descriptive block
gives the TARS binary flag and the offset in absolute G of the hosts.

Needs data/tars/field_rotator_positions.parquet for the rows that use sky positions of field rotators. It is written once from
TARS table 2 (Zenodo 19917941) if its path is given as the first argument. Writes outputs/bias_tests.json.
Run from the top-level directory:  python code/33_bias_tests.py [path/to/tars_table_2.feather]"""
import importlib
import json
import sys
from multiprocessing import get_context

import numpy as np
from scipy.stats import norm
import pandas as pd
from scipy.spatial import cKDTree

from common import N_CPU, DATA, Q_GP, Q_STARS, amplitude_hosts, gold_all, groups, permutation_test, quality_bad, save_json, strata_of, theil_sen, wide_binary_ids

N_PERM = 1_000_000
N_LABEL = 1_000_000
N_BOOT = 500
UNITS = np.array([100.0, 0.05, 0.3])               # as in code/03_build_sample.py
NAMES = ('giant_planets', 'brown_dwarfs', 'q_below_0.1', 'stellar_companions')
G = groups()
GW = groups(include_wide_binaries=True)
A = {k: amplitude_hosts(G[k]) for k in NAMES}
ALL = pd.concat([A['q_below_0.1'], A['stellar_companions']])
MED = {c: float(np.nanmedian(ALL[c])) for c in ('tars_teff', 'tars_Tmag', 'log_prot', 'mh_gspspec_calib')}
rows = []


def ols(x, y):
    """Least-squares slope of y on x.

    Parameters
    ----------
    x, y : ndarray, shape (n,)
        log10 sin i and amplitude residual (dex).

    Returns
    -------
    float
        Slope, in dex per dex of sin i.
    """
    return float(np.polyfit(x, y, 1)[0])


def test(d, seed, column='amp_resid', strata='significance', fn='ts'):
    """Slope of one column on log10 sin i with a stratified permutation test, for one group and one Table B1 case.

    Parameters
    ----------
    d : DataFrame
        Hosts of one group, with columns log_sin_i, significance, t4_Tmag and column.
    seed : int
        Seed of the permutations.
    column : str
        Response column, e.g. 'amp_resid' (dex), 'log_amp' or 'gres'.
    strata : {'significance', 'none', 'tmag'}
        Permutation cells: 12 orbit-significance bins, none, or 8 quantile bins of T magnitude.
    fn : {'ts', 'ols'}
        Theil-Sen or least-squares slope.

    Returns
    -------
    dict
        n, slope (units of column per dex of sin i), sd (permutation sd), sigma (equivalent Gaussian of the
        one-sided p), k (permuted slopes >= observed) and B (number of permutations, N_PERM).
    """
    d = d.reset_index(drop=True)
    if strata == 'significance':
        s = strata_of(d.significance.values)
    elif strata == 'none':
        s = np.zeros(len(d), int)
    else:
        s = np.asarray(pd.qcut(d.t4_Tmag, 8, labels=False, duplicates='drop'))
    if fn == 'ts':
        t = permutation_test(d.log_sin_i.values, d[column].values, s, n_perm=N_PERM, seed=seed)
        return {'n': int(len(d)), 'slope': float(t['slope']), 'sd': float(t['perm_sd']), 'sigma': float(t['sigma']), 'k': int(t['k']), 'B': int(t['B'])}
    # least-squares slope: permuting x within strata leaves var(x) unchanged, so the slope is cov(x, y) / var(x),
    # and the significance is the empirical one-sided permutation p-value, as for the Theil-Sen rows
    x, y = d.log_sin_i.values, d[column].values
    rng = np.random.default_rng(seed)
    xc, yc = x - x.mean(), y - y.mean()
    var_x = np.sum(xc ** 2)
    cells = [np.where(s == v)[0] for v in np.unique(s)]
    null = np.empty(N_PERM)
    chunk = 10_000
    for start in range(0, N_PERM, chunk):
        n = min(chunk, N_PERM - start)
        xs = np.tile(xc, (n, 1))
        for c in cells:
            xs[:, c] = xc[c][np.argsort(rng.random((n, len(c))), axis=1)]
        null[start:start + n] = xs @ yc / var_x
    obs = float(xc @ yc / var_x)
    k = int(np.sum(null >= obs))
    p = (k + 1) / (N_PERM + 1)
    return {'n': int(len(d)), 'slope': obs, 'sd': float(null.std()), 'sigma': float(norm.isf(p)), 'k': k, 'B': int(N_PERM)}


def _label_chunk(args):
    """Worker: slope differences under random relabelling of pooled hosts into two groups.

    Parameters
    ----------
    args : tuple
        (x, y, n_first, n, seed, fn): pooled log10 sin i and response arrays of shape (N,), size of the first group,
        number of relabellings, random seed, and 'ts' or 'ols'.

    Returns
    -------
    ndarray, shape (n,)
        Slope of the first relabelled group minus that of the second.
    """
    x, y, n_first, n, seed, fn = args
    rng = np.random.default_rng(seed)
    f = ols if fn == 'ols' else theil_sen
    out = np.empty(n)
    for b in range(n):
        lab = rng.permutation(len(x)) < n_first
        out[b] = f(x[lab], y[lab]) - f(x[~lab], y[~lab])
    return out


def label_test(d1, d2, column, seed, fn='ts'):
    """Contrast of two group slopes, tested by shuffling the group labels of the pooled hosts (Section 4.3).

    Parameters
    ----------
    d1, d2 : DataFrame
        Hosts of the two groups (e.g. q < 0.1 and SC), with columns log_sin_i and column.
    column : str
        Response column, e.g. 'amp_resid' (dex).
    seed : int
        Base seed. Each of the N_CPU workers uses seed * 1000 + worker index.
    fn : {'ts', 'ols'}
        Theil-Sen or least-squares slope.

    Returns
    -------
    dict
        value (slope of d1 minus slope of d2), sd (sd of the label-permutation null) and p_one_sided.
    """
    x = np.concatenate([d1.log_sin_i.values, d2.log_sin_i.values])
    y = np.concatenate([d1[column].values, d2[column].values])
    f = ols if fn == 'ols' else theil_sen
    obs = f(d1.log_sin_i.values, d1[column].values) - f(d2.log_sin_i.values, d2[column].values)
    with get_context('fork').Pool(N_CPU) as pool:
        null = np.concatenate(pool.map(_label_chunk, [(x, y, len(d1), N_LABEL // N_CPU + 1, seed * 1000 + c, fn) for c in range(N_CPU)]))
    return {'value': float(obs), 'sd': float(null.std()), 'p_one_sided': float((np.sum(null >= obs) + 1) / (len(null) + 1))}


def run(category, label, frames, seed, column='amp_resid', strata='significance', fn='ts'):
    """Compute one row of Table B1 and append it to rows.

    Parameters
    ----------
    category : str
        Block of Table B1, e.g. 'Method', 'Observations' or 'Host sample'.
    label : str
        Name of the case.
    frames : dict of DataFrame
        Group name -> hosts of that group under the change. Missing groups are left blank.
    seed : int
        Base seed. Group i uses seed + i, the contrasts seed + 7 and seed + 8.
    column, strata, fn : str
        Passed to test and label_test.

    Returns
    -------
    None
        The row (per-group test dicts plus diff_q_sc and diff_bd_sc) is appended to the module list rows and printed.
    """
    frames = {k: v.reset_index(drop=True) for k, v in frames.items()}
    row = {'category': category, 'label': label}
    for i, k in enumerate(NAMES):
        row[k] = test(frames[k], seed + i, column, strata, fn) if k in frames else None
    if 'q_below_0.1' in frames and 'stellar_companions' in frames:
        row['diff_q_sc'] = label_test(frames['q_below_0.1'], frames['stellar_companions'], column, seed + 7, fn)
    if 'brown_dwarfs' in frames and 'stellar_companions' in frames:
        row['diff_bd_sc'] = label_test(frames['brown_dwarfs'], frames['stellar_companions'], column, seed + 8, fn)
    rows.append(row)
    f = lambda r: '%3d %+.2f(%+.1fs)' % (r['n'], r['slope'], r['sigma']) if r else '       --      '
    g = lambda r: '%+.2f+/-%.2f p=%.3f' % (r['value'], r['sd'], r['p_one_sided']) if r else '        --         '
    print('%-12s %-44s | %s | %s | %s | %s | %s | %s' % (category, label, *(f(row[k]) for k in NAMES), g(row.get('diff_q_sc')), g(row.get('diff_bd_sc'))), flush=True)


def subset(keep, source=None):
    """Apply one host selection to every group.

    Parameters
    ----------
    keep : callable
        Takes a group DataFrame and returns a boolean mask.
    source : dict of DataFrame, optional
        Group name -> hosts. Defaults to A, the amplitude-test hosts.

    Returns
    -------
    dict of DataFrame
        Group name -> selected hosts, for the names in NAMES.
    """
    source = source or A
    return {k: source[k][keep(source[k])] for k in NAMES}


def resid_lin(y, cols):
    """Residual of y after a linear least-squares fit on an intercept and the given columns.

    Parameters
    ----------
    y : ndarray, shape (n,)
        Variable to residualise.
    cols : list of ndarray, each shape (n,)
        Regressors.

    Returns
    -------
    ndarray, shape (n,)
        y minus its fitted value, in the units of y.
    """
    X = np.column_stack([np.ones(len(y))] + list(cols))
    return y - X @ np.linalg.lstsq(X, y, rcond=None)[0]


def standardise(v):
    """Subtract the mean and divide by the standard deviation.

    Parameters
    ----------
    v : ndarray, shape (n,)
        Host property in any units.

    Returns
    -------
    ndarray, shape (n,)
        Dimensionless standardised values.
    """
    return (v - v.mean()) / v.std()


run('Baseline', 'Adopted analysis', A, 100)

# ---------------- analysis method ----------------
run('Method', 'Permutation without significance bins', A, 110, strata='none')
run('Method', 'Permutation within bins of T magnitude', A, 120, strata='tmag')


def within_host(d, quadratic=False):
    """Hosts-only adjustment as in code/19_adjustment_check.py, with no field-star reference (Table B1, within-host rows).

    log10 sin i and the raw log10 amplitude are both regressed on standardised Teff, log P and T magnitude.

    Parameters
    ----------
    d : DataFrame
        Hosts of one group, with columns tars_teff, log_prot, tars_Tmag, log_sin_i and log_amp.
    quadratic : bool
        If True, also regress on the squares and cross terms.

    Returns
    -------
    DataFrame
        Copy of d with log_sin_i and amp_resid replaced by the two residuals.
    """
    t, p, m = standardise(d.tars_teff.values), standardise(d.log_prot.values), standardise(d.tars_Tmag.values)
    Z = [t, p, m] + ([t ** 2, p ** 2, m ** 2, t * p, t * m, p * m] if quadratic else [])
    return d.assign(log_sin_i=resid_lin(d.log_sin_i.values, Z), amp_resid=resid_lin(d.log_amp.values, Z))


run('Method', 'Within-host linear adjustment', {k: within_host(A[k]) for k in NAMES}, 130)
run('Method', 'Within-host quadratic adjustment', {k: within_host(A[k], True) for k in NAMES}, 140)
run('Method', 'Within-host linear, without significance bins', {k: within_host(A[k]) for k in NAMES}, 150, strata='none')
run('Method', 'Raw amplitude, no reference', A, 160, column='log_amp')
run('Method', 'Least-squares slope', A, 170, fn='ols')
c = np.polyfit(ALL.log_prot, ALL.amp_resid, 1)
run('Method', 'Period dependence of the residual removed', {k: A[k].assign(amp_resid=A[k].amp_resid - np.polyval(c, A[k].log_prot)) for k in NAMES}, 180)

pos_file = DATA / 'tars' / 'field_rotator_positions.parquet'
if not pos_file.exists() and len(sys.argv) > 1:
    import pyarrow.feather as pf
    from astropy_healpix import healpy as hp
    t2 = pf.read_table(sys.argv[1], columns=['TICID', 'dr3_source_id']).to_pandas().drop_duplicates('TICID').dropna()
    theta, phi = hp.pix2ang(4096, t2.dr3_source_id.astype('int64').values // 2 ** 35, nest=True)
    pd.DataFrame({'TICID': t2.TICID.values, 'ra': np.degrees(phi), 'dec': 90 - np.degrees(theta)}).to_parquet(pos_file, index=False)
uv = lambda ra, dec: np.column_stack([np.cos(np.radians(dec)) * np.cos(np.radians(ra)), np.cos(np.radians(dec)) * np.sin(np.radians(ra)), np.sin(np.radians(dec))])
rot = pd.read_parquet(DATA / 'tars' / 'tars_field_rotators.parquet')
rot = rot[(rot.ruwe < 1.25) & (~rot.flag_multiple_periods.astype(bool))].reset_index(drop=True)
rot_prop = np.column_stack([rot.teff, np.log10(rot.adopted_period), rot.Tmag]) / UNITS
rot_log = np.log10(rot.median_amplitude.values)
_, nb = cKDTree(rot_prop).query(rot_prop, k=65)
rot['amp_resid'] = rot_log - np.median(rot_log[nb[:, 1:]], axis=1)      # each field rotator against its 64 nearest others, as for the hosts
has_pos = pos_file.exists()
if has_pos:
    rot = rot.merge(pd.read_parquet(pos_file), on='TICID', how='left')
    ok_pos = rot.ra.notna().values
    rot_sky = cKDTree(uv(rot.ra.values[ok_pos], rot.dec.values[ok_pos]))
    pos_index = np.flatnonzero(ok_pos)

    def local(d, radius=5.0):
        """Amplitude residual against the 64 matched field rotators within radius deg of each host on the sky.

        Parameters
        ----------
        d : DataFrame
            Hosts of one group, with columns ra, dec (deg), tars_teff, log_prot, tars_Tmag and log_amp.
        radius : float
            Sky radius in deg.

        Returns
        -------
        DataFrame
            Copy of d with amp_resid (dex) replaced, hosts with fewer than 64 rotators in the radius dropped.
        """
        hu = uv(d.ra.values, d.dec.values)
        hprop = np.column_stack([d.tars_teff, d.log_prot, d.tars_Tmag]) / UNITS
        out = np.full(len(d), np.nan)
        for i in range(len(d)):
            loc = pos_index[np.array(rot_sky.query_ball_point(hu[i], 2 * np.sin(np.radians(radius) / 2)), int)]
            if len(loc) >= 64:
                nearest = loc[np.argsort(((rot_prop[loc] - hprop[i]) ** 2).sum(1))[:64]]
                out[i] = d.log_amp.values[i] - np.median(rot_log[nearest])
        d = d.assign(amp_resid=out)
        return d[np.isfinite(d.amp_resid)]

    run('Method', 'Field-star reference within 5 deg', {k: local(A[k]) for k in NAMES}, 190)

# ---------------- observations ----------------
run('Observations', 'Stricter dark-companion classification', subset(lambda d: (d.p_dark >= 0.99) & (d.c_bright < 0.03)), 200)
run('Observations', 'Inclination uncertainty < 20 deg', subset(lambda d: d.inclination_error < 20), 210)
run('Observations', 'Inclination uncertainty < 10 deg', subset(lambda d: d.inclination_error < 10), 220)
run('Observations', 'Resolved wide binaries kept', {k: amplitude_hosts(GW[k]) for k in NAMES}, 230)
run('Observations', 'Hosts with 0.08 <= q < 0.12 removed', subset(lambda d: ~d.q.between(0.08, 0.12, inclusive='left')), 240)
run('Observations', 'Contamination ratio below 0.1', subset(lambda d: d.tess_contamratio.fillna(0) < 0.1), 250)
run('Observations', 'Hosts fainter than T = 10', subset(lambda d: d.t4_Tmag >= 10), 260)
run('Observations', 'Rotation period < 12 d', subset(lambda d: d.prot < 12), 270)
sectors = pd.read_csv(DATA / 'tars' / 'tars_t2_host_sectors.csv').drop_duplicates('dr3_source_id').set_index('dr3_source_id')


def consistent(d):
    """Mask of hosts whose TARS sector periods agree (at least two sectors, none more than 10% off).

    Parameters
    ----------
    d : DataFrame
        Hosts of one group, with column dr3_source_id.

    Returns
    -------
    ndarray of bool, shape (len(d),)
        True for hosts with consistent sector periods. Hosts missing from the sector table are False.
    """
    r = sectors.reindex(d.dr3_source_id.values)
    n_sec = np.array([len([v for v in str(s).split(',') if v not in ('', 'nan')]) for s in r.sector_periods])
    return (n_sec >= 2) & ~r.flag_multiple_periods.fillna(True).astype(bool).values


run('Observations', 'Consistent sector periods', subset(consistent), 280)
run('Observations', 'Rotation periods < 5 d removed', subset(lambda d: d.prot >= 5), 290)
THR = json.loads((DATA / 'selection' / 'detection_threshold.json').read_text())['2.5']
run('Observations', 'Known truncation, 0.3 dex', subset(lambda d: np.log10(d.amp_pct.values) - np.interp(d.t4_Tmag.values, THR['tmag'], THR['log_amp']) > 0.3), 300)

# Gaia DR4 epoch photometry, as code/31_gaia_epoch.py (most active half within giant planets, brown dwarfs and stellar companions)
TEFF = 'teff_gspspec_calib'
phot = pd.read_parquet(DATA / 'gaia_epoch' / 'epoch_photometry_g_hosts.parquet').dropna(subset=['g_flux', 'g_obs_time'])
met = {}
for sid, x in phot.groupby('source_id'):
    f = x.g_flux.values / np.median(x.g_flux.values)
    mad = 1.4826 * np.median(np.abs(f - 1))
    kept = np.abs(f - 1) < 5 * mad
    if kept.sum() >= 20:
        met[int(sid)] = np.log10(np.std(f[kept]))
gs = gold_all().drop_duplicates('source_id')
gs = gs[~gs.source_id.isin(wide_binary_ids()) & gs.source_id.isin(met.keys())].copy()
gs['metric'] = gs.source_id.map(met)
act = pd.read_csv(DATA / 'gaia_epoch' / 'ca_irt_activity_hosts.csv', dtype={'source_id': 'int64'}).dropna(subset=['activityindex'])
act = act.merge(gs[['source_id', TEFF]], on='source_id').dropna(subset=[TEFF])
act['activity'] = resid_lin(act.activityindex.values, [act[TEFF].values])
gs = gs.merge(act[['source_id', 'activity']], on='source_id').dropna(subset=[TEFF, 'phot_g_mean_mag', 'bp_rp', 'log_sin_i', 'significance', 'activity'])
pops = {'gp': gs[gs.q < Q_GP], 'bd': gs[(gs.q >= Q_GP) & (gs.q < Q_STARS)], 'sc': gs[gs.q >= Q_STARS]}
sel = {k: v[v.activity > v.activity.median()] for k, v in pops.items()}
gaia = {}
for k, d in (('giant_planets', sel['gp']), ('brown_dwarfs', sel['bd']), ('q_below_0.1', pd.concat([sel['gp'], sel['bd']])), ('stellar_companions', sel['sc'])):
    gaia[k] = d.assign(gres=resid_lin(d.metric.values, [d[TEFF].values, d.phot_g_mean_mag.values, d.bp_rp.values]))
run('Observations', 'Gaia DR4 epoch photometry', gaia, 310, column='gres')

# ---------------- host sample ----------------
run('Host sample', 'Orbital inclination above 45 deg', subset(lambda d: d.inc_folded > 45), 400)
for j, (col, lab) in enumerate((('tars_teff', 'Teff'), ('tars_Tmag', 'T magnitude'), ('log_prot', 'Rotation period'), ('mh_gspspec_calib', '[M/H]'))):
    run('Host sample', '%s below median' % lab, subset(lambda d, c=col: d[c] < MED[c]), 410 + 20 * j)
    run('Host sample', '%s above median' % lab, subset(lambda d, c=col: d[c] >= MED[c]), 420 + 20 * j)
run('Host sample', 'Eccentricity < 0.4', subset(lambda d: d.eccentricity < 0.4), 500)
run('Host sample', 'Eccentricity >= 0.4', subset(lambda d: d.eccentricity >= 0.4), 510)
cols = ['tars_teff', 'tars_Tmag', 'log_prot']
ref, scd = A['q_below_0.1'].dropna(subset=cols).reset_index(drop=True), A['stellar_companions'].dropna(subset=cols)
mu, sdv = ref[cols].mean(), ref[cols].std()
dist = np.sqrt(((((scd[cols] - mu) / sdv).values[:, None, :] - ((ref[cols] - mu) / sdv).values[None]) ** 2).sum(-1))
matched = ref.iloc[np.argsort(dist, axis=1)[:, :2].ravel()].drop_duplicates('source_id')
run('Host sample', 'Matched to stellar-companion hosts', {'q_below_0.1': matched, 'stellar_companions': A['stellar_companions']}, 520)

# ---------------- field-star controls (expected slope zero) ----------------
controls = []
fc = importlib.import_module('11_field_control')
searched = fc.load_field_stars()
for sky in (2.5, 5.0):
    entry = {'label': 'Searched field stars within %.1f deg' % sky}
    for i, k in enumerate(NAMES):
        r = fc.control(G[k][~quality_bad(G[k])], searched, sky, 600 + i)
        entry[k] = {'slope': r['slope'], 'sd': r['sd'], 'n_hosts': r['N_hosts']}
    controls.append(entry)


def rotator_control(hosts, seed, radius=None):
    """Field-star control: slope of matched field rotators given the inclination of their host (expected zero).

    Eight rotators per host, matched in Teff, T magnitude and rotation period as for the reference, optionally within
    radius deg of the host. The uncertainty is a bootstrap over hosts.

    Parameters
    ----------
    hosts : DataFrame
        Hosts of one group, with columns tars_teff, log_prot, tars_Tmag, log_sin_i and, if radius is set, ra and dec (deg).
    seed : int
        Seed of the bootstrap.
    radius : float or None
        Sky radius in deg, or None for no sky restriction.

    Returns
    -------
    dict
        slope (rotator amp_resid in dex per dex of sin i), sd (bootstrap sd over N_BOOT resamples) and n_hosts.
    """
    hosts = hosts.reset_index(drop=True)
    hprop = np.column_stack([hosts.tars_teff, hosts.log_prot, hosts.tars_Tmag]) / UNITS
    if radius is None:
        idx = cKDTree(rot_prop).query(hprop, k=8)[1]
    else:
        hu = uv(hosts.ra.values, hosts.dec.values)
        idx = np.zeros((len(hosts), 8), int)
        for i in range(len(hosts)):
            loc = pos_index[np.array(rot_sky.query_ball_point(hu[i], 2 * np.sin(np.radians(radius) / 2)), int)]
            if len(loc) < 8:
                raise ValueError('fewer than 8 field rotators within %.1f deg of host %d' % (radius, i))
            idx[i] = loc[np.argsort(((rot_prop[loc] - hprop[i]) ** 2).sum(1))[:8]]
    x = hosts.log_sin_i.values
    y = rot.amp_resid.values[idx]

    def slope(h):
        """Theil-Sen slope of the matched rotators' amplitude residuals on their host's log10 sin i.

        Parameters
        ----------
        h : ndarray of int
            Host indices (possibly repeated, for the bootstrap).

        Returns
        -------
        float
            Slope, in dex per dex of sin i.
        """
        return theil_sen(np.repeat(x[h], 8), y[h].ravel())

    rng = np.random.default_rng(seed)
    boots = [slope(rng.integers(0, len(hosts), len(hosts))) for _ in range(N_BOOT)]
    return {'slope': slope(np.arange(len(hosts))), 'sd': float(np.std(boots)), 'n_hosts': int(len(hosts))}


for label, radius in (('Field rotators matched as the reference', None),) + ((('Field rotators matched as the reference, within 5 deg', 5.0),) if has_pos else ()):
    entry = {'label': label}
    for i, k in enumerate(NAMES):
        entry[k] = rotator_control(A[k], 700 + i, radius)
    controls.append(entry)
for e in controls:
    print('Control      %-44s | ' % e['label'] + ' | '.join('%+.2f+/-%.2f' % (e[k]['slope'], e[k]['sd']) for k in NAMES), flush=True)

# ---------------- descriptive checks ----------------
t2h = pd.read_csv(DATA / 'tars' / 'tars_t2_hosts.csv')[['dr3_source_id', 'ruwe', 'non_single_star']].drop_duplicates('dr3_source_id').rename(
    columns={'ruwe': 'dr3_ruwe', 'non_single_star': 'dr3_nss'})
mg = lambda d: d.phot_g_mean_mag + 5 * np.log10(d.parallax / 100.0)
base = G['q_below_0.1'].dropna(subset=['phot_g_mean_mag', 'bp_rp', 'parallax'])
cmd = np.polyfit(base.bp_rp, mg(base), 3)
descriptive = {}
for k in ('giant_planets', 'brown_dwarfs', 'stellar_companions'):
    d = A[k].merge(t2h, on='dr3_source_id', how='left')
    flag = d.flag_possible_binary.astype(bool)
    dr3 = (d.dr3_ruwe > 1.4) | (d.dr3_nss > 0)
    off = mg(d) - np.polyval(cmd, d.bp_rp)
    descriptive[k] = {'n': int(len(d)), 'tars_binary_flag': float(flag.mean()), 'dr3_ruwe_or_nss': float(dr3.mean()), 'flag_without_dr3': int((flag & ~dr3).sum()),
                      'median_dr3_ruwe': float(d.dr3_ruwe.median()), 'median_inclination_error': float(d.inclination_error.median()),
                      'median_eccentricity': float(d.eccentricity.median()), 'median_mg_offset': float(off.median()), 'n_brighter_0.3': int((off < -0.3).sum())}
    print('%-20s %s' % (k, {a: round(b, 3) if isinstance(b, float) else b for a, b in descriptive[k].items()}))

save_json('bias_tests.json', {'medians': MED, 'n_perm': N_PERM, 'n_label': N_LABEL, 'rows': rows, 'controls': controls, 'descriptive': descriptive})
print('\nwritten outputs/bias_tests.json')
