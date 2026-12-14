"""Obliquity dispersions from the simulated slopes (Section 3.3, Section 4.3, Table 1, Appendix D).

Likelihood: kernel density of the simulated slopes at each grid dispersion, evaluated at the observed slope, interpolated in
sigma (0.05-180 deg). Prior: Fabrycky & Winn (2009), p(kappa) ~ (1 + kappa^2)^(-3/4) with kappa = sigma^-2 (sigma in rad),
transformed to sigma. Quoted: posterior median and central 68% interval; 95% upper limit.
Also: prior uniform in sigma; posterior median for simulated perfect alignment; coverage of the intervals (half of the
simulations as likelihood, the other half as mock data); the limits for the slopes of the hosts-only adjustment; the limits
with a simulated reference conditioned on detection.
Needs outputs/sims/ from 12_simulate_slopes.py and outputs/adjustment.json from 19_adjustment_check.py.  Writes outputs/dispersion.json.  Run from the top-level directory:  python code/13_dispersion.py"""
import json
from pathlib import Path

import numpy as np
from scipy.stats import gaussian_kde

from common import OUT, save_json

FINE = np.linspace(0.05, 180, 3600)
KAPPA = 1.0 / np.deg2rad(FINE) ** 2
PRIOR = {'FW': (1 + KAPPA ** 2) ** -0.75 * 2.0 / np.deg2rad(FINE) ** 3, 'uniform': np.ones_like(FINE)}


def load(name):
    """Read one file of simulated slopes and check that every grid point is usable for a kernel density.

    Parameters
    ----------
    name : str
        File name in outputs/sims/, e.g. 'slopes_giant_planets_beta1.00.json'.

    Returns
    -------
    dict
        'observed' (float, observed Theil-Sen slope), 'meta' (dict) and 'sims' (dict of grid key to list of slopes).
        Exits if a grid point holds fewer than 95% of nsim finite, non-constant slopes.
    """
    d = json.loads(Path(OUT / 'sims' / name).read_text())
    # every grid point must hold enough finite, non-constant simulated slopes for the kernel density estimate
    for key, values in d['sims'].items():
        v = np.asarray(values, float)
        if len(v) < 0.95 * d['meta']['nsim'] or not np.all(np.isfinite(v)) or np.std(v) == 0:
            raise SystemExit('%s, grid point %s: %d usable simulated slopes of %d requested' % (name, key, len(v), d['meta']['nsim']))
    return d


def grid_of(d):
    """Sorted dispersion grid of a simulation file, without the isotropic point.

    Parameters
    ----------
    d : dict
        Simulation file as returned by load.

    Returns
    -------
    keys : list of str
        Grid keys of d['sims'], sorted numerically.
    sig : ndarray, shape (n_grid,)
        The same dispersions as floats, deg.
    """
    keys = sorted([k for k in d['sims'] if k != 'iso'], key=float)
    return keys, np.array([float(k) for k in keys])


def posterior_from(sims_by_key, keys, sig, obs, prior):
    """Posterior quantiles of sigma on the FINE grid for one or more observed slopes (Section 3.3).

    Parameters
    ----------
    sims_by_key : dict of str to list of float
        Simulated slopes at each grid dispersion.
    keys : list of str
        Grid keys to use, in the order of sig.
    sig : ndarray, shape (n_grid,)
        Grid dispersions, deg.
    obs : ndarray, shape (n_obs,)
        Observed (or mock) Theil-Sen slopes.
    prior : ndarray, shape (len(FINE),)
        Prior density on FINE (PRIOR['FW'] or PRIOR['uniform']).

    Returns
    -------
    tuple of 4 ndarray, each shape (n_obs,)
        16th, 50th, 84th and 95th percentiles of sigma, deg.
    """
    like = np.array([gaussian_kde(np.asarray(sims_by_key[k]))(obs) for k in keys])      # (n_grid, n_obs)
    like = np.atleast_2d(like.T)
    post = np.array([np.interp(FINE, sig, row) for row in like]) * prior[None, :]
    cdf = np.cumsum(post, axis=1)
    cdf /= cdf[:, -1:]
    q = lambda p: FINE[np.argmax(cdf >= p, axis=1)]
    return q(0.16), q(0.5), q(0.84), q(0.95)


def summary(name, prior='FW'):
    """Dispersion posterior summary for the observed slope of one simulation file (Table 1).

    Parameters
    ----------
    name : str
        File name in outputs/sims/.
    prior : str
        'FW' (Fabrycky & Winn 2009) or 'uniform' in sigma.

    Returns
    -------
    dict
        'observed' (slope), 'median', 'lo68', 'hi68' (central 68% interval) and 'up95' (95% upper limit), deg.
    """
    d = load(name)
    keys, sig = grid_of(d)
    lo, med, hi, up = posterior_from(d['sims'], keys, sig, np.array([d['observed']]), PRIOR[prior])
    return {'observed': d['observed'], 'median': float(med[0]), 'lo68': float(lo[0]), 'hi68': float(hi[0]), 'up95': float(up[0])}


def perfect_alignment_median(name, prior='FW', n=300):
    """Median posterior median of sigma when the data are simulated with perfect alignment.

    Parameters
    ----------
    name : str
        File name in outputs/sims/.
    prior : str
        'FW' or 'uniform'.
    n : int
        Number of mock data sets taken from the second half of the sigma = 0 simulations.

    Returns
    -------
    float
        Median over mock data sets of the posterior median, deg.

    Notes
    -----
    The first half of every grid point serves as likelihood, so mock data and likelihood never share simulations.
    """
    d = load(name)
    keys, sig = grid_of(d)
    n_half = len(d['sims']['0']) // 2
    half = {k: d['sims'][k][:n_half] for k in keys}
    mock = np.asarray(d['sims']['0'][n_half:n_half + n])
    med = posterior_from(half, keys, sig, mock, PRIOR[prior])[1]
    return float(np.median(med))


def coverage(name, prior='FW', truths=('0', '4', '10', '16', '20', '26', '30', '40')):
    """Frequentist coverage of the posterior intervals at several true dispersions (Appendix D).

    Parameters
    ----------
    name : str
        File name in outputs/sims/.
    prior : str
        'FW' or 'uniform'.
    truths : tuple of str
        Grid keys of the true dispersions, deg.

    Returns
    -------
    dict of str to dict
        Per truth: 'cov68' (fraction of 68% intervals containing it), 'cov95_upper' (fraction below the 95% upper
        limit) and 'median_of_medians' (deg), from up to 1000 mock data sets.

    Notes
    -----
    First half of the simulations is the likelihood, the second half the mock data.
    """
    d = load(name)
    keys, sig = grid_of(d)
    n_half = len(d['sims']['0']) // 2
    half = {k: d['sims'][k][:n_half] for k in keys}
    out = {}
    for t in truths:
        mock = np.asarray(d['sims'][t][n_half:n_half + 1000])
        lo, med, hi, up = posterior_from(half, keys, sig, mock, PRIOR[prior])
        tv = float(t)
        out[t] = {'cov68': float(np.mean((lo <= tv) & (tv <= hi))), 'cov95_upper': float(np.mean(tv <= up)), 'median_of_medians': float(np.median(med))}
    return out


def half_up(v):
    """Round half up to an integer (Python round would round half to even).

    Parameters
    ----------
    v : float
        Value to round, deg.

    Returns
    -------
    int
        floor(v + 0.5).
    """
    return int(np.floor(v + 0.5))


def cells(r):
    """Format a dispersion summary as a LaTeX table cell median^{+upper}_{-lower} in whole degrees.

    Parameters
    ----------
    r : dict
        Summary with 'median', 'lo68' and 'hi68', deg (from summary).

    Returns
    -------
    str
        LaTeX math string, bounds rounded half up before differencing.
    """
    m = half_up(r['median'])
    return '$%d^{+%d}_{-%d}$' % (m, half_up(r['hi68']) - m, m - half_up(r['lo68']))


results = {}
print('== Table 1 dispersions (posterior median, 68% interval; FW prior)')
for group in ('giant_planets', 'brown_dwarfs', 'q_below_0.1', 'stellar_companions'):
    for beta in (1.0, 0.65):
        name = 'slopes_%s_beta%.2f.json' % (group, beta)
        fw = summary(name, 'FW')
        un = summary(name, 'uniform')
        key = '%s_beta%.2f' % (group, beta)
        results[key] = {'FW': fw, 'uniform': un, 'perfect_alignment_median': perfect_alignment_median(name)}
        print('%-20s beta %.2f | slope %.3f | FW %s (median %.1f, 68%% %.1f-%.1f, 95%% < %.1f) | uniform median %.1f, 95%% < %.1f | '
              'median under perfect alignment %.1f' % (
                  group, beta, fw['observed'], cells(fw), fw['median'], fw['lo68'], fw['hi68'], fw['up95'], un['median'], un['up95'],
                  results[key]['perfect_alignment_median']), flush=True)

print('\n== Coverage of the posteriors (Appendix D)')
for group in ('giant_planets', 'brown_dwarfs', 'q_below_0.1'):
    for beta in (1.0, 0.65):
        for prior in ('FW',):
            c = coverage('slopes_%s_beta%.2f.json' % (group, beta), prior)
            results['coverage_%s_beta%.2f_%s' % (group, beta, prior)] = c
            print('%-14s beta %.2f %-7s | 68%%: %s | 95%% upper: %s' % (group, beta, prior, ' '.join('%s:%.2f' % (t, v['cov68']) for t, v in c.items()),
                                                                        ' '.join('%s:%.2f' % (t, v['cov95_upper']) for t, v in c.items())), flush=True)

print('\n== Dispersion limits for the slopes of the alternative treatments of stellar properties (Section 4.3)')
# The simulations describe the field-matched residual of the full sample, so this is exact only for the adopted slope and
# approximate for the hosts-only slopes, which use the same hosts but another adjustment.
adjustment = json.loads(Path(OUT / 'adjustment.json').read_text())
alternatives = {'hosts_linear': adjustment['q_below_0.1']['hosts_linear']['slope'], 'hosts_quadratic': adjustment['q_below_0.1']['hosts_quadratic']['slope']}
for beta in (1.0,):
    d = load('slopes_q_below_0.1_beta%.2f.json' % beta)
    keys, sig = grid_of(d)
    for name, slope in alternatives.items():
        observed = slope
        out = {}
        for prior in ('FW', 'uniform'):
            lo, med, hi, up = posterior_from(d['sims'], keys, sig, np.array([observed]), PRIOR[prior])
            out[prior] = {'median': float(med[0]), 'lo68': float(lo[0]), 'hi68': float(hi[0]), 'up95': float(up[0])}
        results['alt_slope_q_below_0.1_beta%.2f_%s' % (beta, name)] = {'slope': float(observed), **out}
        print('q<0.1 beta %.2f, %-15s slope %.3f | FW: median %.1f, 95%% < %.1f | uniform prior: 95%% < %.1f' % (beta, name, observed, out['FW']['median'], out['FW']['up95'], out['uniform']['up95']))

print('\n== Simulated reference conditioned on detection (Appendix D): the median of detected isotropic field stars is subtracted')
for key, beta in (('giant_planets', 1.0), ('q_below_0.1', 1.0), ('q_below_0.1', 0.65)):
    name = 'slopes_%s_beta%.2f_detref.json' % (key, beta)
    d = load(name)
    out = {prior: summary(name, prior) for prior in ('FW', 'uniform')}
    out['aligned_slope'] = float(np.mean(d['sims']['0']))
    out['isotropic_slope'] = float(np.mean(d['sims']['iso']))
    results['detref_%s_beta%.2f' % (key, beta)] = out
    print('%-14s beta %.2f | aligned slope %.3f, isotropic %.3f | FW: median %.1f (68%% %.1f-%.1f), 95%% < %.1f | uniform prior: 95%% < %.1f' % (
        key, beta, out['aligned_slope'], out['isotropic_slope'], out['FW']['median'], out['FW']['lo68'], out['FW']['hi68'], out['FW']['up95'], out['uniform']['up95']))

print('\n== Giant planets and brown dwarfs split at e = 0.4 (Section 5.2; 12_simulate_slopes.py --ecc low/high)')
for half in ('low', 'high'):
    for beta in (1.0, 0.65):
        name = 'slopes_q_below_0.1_beta%.2f_ecc_%s.json' % (beta, half)
        out = {prior: summary(name, prior) for prior in ('FW', 'uniform')}
        results['ecc_%s_q_below_0.1_beta%.2f' % (half, beta)] = out
        print('e %-4s beta %.2f | slope %.3f | FW: median %.1f (68%% %.1f-%.1f), 95%% < %.1f | uniform prior: 95%% < %.1f' % (
            half, beta, out['FW']['observed'], out['FW']['median'], out['FW']['lo68'], out['FW']['hi68'], out['FW']['up95'], out['uniform']['up95']))

save_json('dispersion.json', results)
print('\nwritten outputs/dispersion.json')
