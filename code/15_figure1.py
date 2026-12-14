"""Figure 1 (three panels): amplitude residual against orbital inclination, with the trend expected for perfectly aligned spins.
Run from the top-level directory:  python code/15_figure1.py   -> outputs/fig_amplitude_cjbd.pdf/.png
Amplitude only, both quality rules. Curves show the perfect-alignment prediction for beta = 1 and beta = 0.65."""
import json
from pathlib import Path
import os
import shutil

import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

from common import DATA, OUT, PROT_MIN, LOG_P_CENTRE, groups, amplitude_hosts, kept_if_detected, quality_bad, selection_covariates, selection_medians, twin_log_periods, period_weights
G = groups()

os.environ['PATH'] = os.environ['PATH'] + os.pathsep + '/Library/TeX/texbin'     # MacTeX, when not already on the PATH
plt.rcParams.update({'font.size': 17, 'font.family': 'serif', 'font.weight': 'bold', 'axes.labelweight': 'bold', 'axes.linewidth': 1.1,
                     'xtick.direction': 'in', 'ytick.direction': 'in', 'savefig.dpi': 300})
if shutil.which('latex'):
    plt.rcParams.update({'text.usetex': True, 'text.latex.preamble': r'\usepackage{bm}\renewcommand{\seriesdefault}{\bfdefault}\boldmath'})
else:
    # without a TeX installation: matplotlib's own mathtext, Computer Modern
    plt.rcParams.update({'font.serif': ['cmr10'], 'mathtext.fontset': 'cm', 'axes.formatter.use_mathtext': True})
THR = json.loads(Path(DATA / 'selection' / 'detection_threshold.json').read_text())['2.5']
GRID = np.linspace(20, 89, 70)
WIDTH = 10.0   # deg, Gaussian kernel, broadened per host by its inclination error
rng = np.random.default_rng(0)


def smooth(x, y, e, g=GRID):
    """Gaussian-kernel mean of y on a grid of inclinations, each host spread over its inclination uncertainty.

    Parameters
    ----------
    x : ndarray, shape (n,)
        Folded orbital inclinations, in deg.
    y : ndarray, shape (n,)
        Amplitude residuals, in dex.
    e : ndarray, shape (n,)
        Inclination errors, in deg (0 where missing).
    g : ndarray, shape (m,)
        Evaluation grid of inclinations, in deg.

    Returns
    -------
    ndarray, shape (m,)
        Smoothed residual in dex. The kernel width of each host is sqrt(WIDTH^2 + e^2) deg.
    """
    width = np.sqrt(WIDTH ** 2 + e ** 2)
    w = np.exp(-0.5 * ((g[:, None] - x[None, :]) / width[None, :]) ** 2) / width[None, :]
    return (w * y[None, :]).sum(axis=1) / w.sum(axis=1)


def aligned_prediction(group, beta, n_rep=200, n_field=200):
    """Smoothed amplitude residual expected for perfectly aligned spins (black curves of Figure 1).

    Simulates host amplitudes with the selection model of the group, applies detection and the quality rules, and
    subtracts a simulated matched-field median, as in code/12_simulate_slopes.py.

    Parameters
    ----------
    group : str
        Group key of G, e.g. 'giant_planets'.
    beta : float
        Exponent of sin i in the amplitude relation (1 or 0.65 in the figure).
    n_rep : int
        Number of simulated realisations, pooled before smoothing.
    n_field : int
        Size factor of the simulated isotropic field sample (n_field * 50 stars).

    Returns
    -------
    ndarray, shape (len(GRID),)
        Smoothed amplitude residual in dex on GRID (deg).
    """
    hosts = G[group][~quality_bad(G[group])].reset_index(drop=True)        # as in code/12_simulate_slopes.py
    nu = selection_medians(group, beta)
    n = len(hosts)
    fit = hosts[kept_if_detected(hosts) & ~((hosts.rot_detected == 1) & (hosts.prot < PROT_MIN))]      # the hosts of the selection fit, which standardises v_tan the same way
    cov = selection_covariates(hosts)
    vel = np.nan_to_num((hosts.vtan.values - np.nanmean(fit.vtan.values)) / np.nanstd(fit.vtan.values))
    mean0 = cov @ np.array([nu['g%d' % k] for k in range(cov.shape[1])])
    s = np.exp(nu['log_s'])
    c_p = nu.get('cP', 0.0)
    twins = twin_log_periods(hosts)
    cdf = np.cumsum(period_weights(mean0, c_p, s, beta, np.interp(hosts.t4_Tmag.values, THR['tmag'], THR['log_amp']), twins), axis=1)
    p_active = 1.0 / (1.0 + np.exp(-(nu['a0'] + nu['a1'] * vel)))
    level = np.interp(hosts.t4_Tmag.values, THR['tmag'], THR['log_amp'])
    # matched field stars: isotropic spins with the same covariates and period, median log amplitude of those detected (the
    # data use the median of the field rotators matched in Teff, period and T mag, code/03_build_sample.py); tabulated against
    # the distance of the mean log amplitude above the threshold
    response = beta * np.log10(np.clip(np.sqrt(1 - rng.uniform(0, 1, n_field * 50) ** 2), 1e-3, 1)) + s * rng.normal(size=n_field * 50)
    grid = np.linspace(-4, 4, 161)
    table = np.array([np.median(response[d + response > 0]) if np.sum(d + response > 0) >= 50 else np.nan for d in grid])
    kept = kept_if_detected(hosts).values      # the quality rules, as in the main simulations (code/12_simulate_slopes.py)
    folded = np.minimum(hosts.inclination.values, 180 - hosts.inclination.values)
    err = hosts.inclination_error.fillna(0).values
    xs, rs, es = [], [], []
    for _ in range(n_rep):
        i_true = np.deg2rad(hosts.inclination.values + hosts.inclination_error.fillna(0).values * rng.normal(size=n))
        node = np.minimum((cdf < rng.random((n, 1)) * cdf[:, -1:]).sum(axis=1), cdf.shape[1] - 1)
        period_term = c_p * (twins[np.arange(n), node] - LOG_P_CENTRE)
        y = mean0 + period_term + beta * np.log10(np.clip(np.abs(np.sin(i_true)), 1e-3, 1)) + s * rng.normal(size=n)
        field_median = mean0 + period_term + np.interp(mean0 + period_term - level, grid, table, left=np.nan, right=np.nan)
        det = (rng.random(n) < p_active) & (y > level) & np.isfinite(field_median) & kept
        xs.append(folded[det])
        rs.append((y - field_median)[det])
        es.append(err[det])
    return smooth(np.concatenate(xs), np.concatenate(rs), np.concatenate(es))


panels = [('giant_planets', 'Giant planets\n$q<0.0276$', '#2166ac'), ('brown_dwarfs', 'Brown dwarfs\n$0.0276\\leq q<0.1$', '#7b3294'),
          ('stellar_companions', 'Stellar companions\n$q\\geq0.1$', '#d6604d')]
fig, axes = plt.subplots(1, 3, figsize=(17, 5), sharey=True, gridspec_kw={'wspace': 0.13})
for k, (ax, (group, title, colour)) in enumerate(zip(axes, panels)):
    d = amplitude_hosts(G[group])
    x = d.inc_folded.values
    y = d.amp_resid.values
    e = d.inclination_error.fillna(0).values
    boots = np.array([smooth(x[pick], y[pick], e[pick]) for pick in (rng.integers(0, len(x), len(x)) for _ in range(400))])
    ax.fill_between(GRID, np.percentile(boots, 16, axis=0), np.percentile(boots, 84, axis=0), color=colour, alpha=0.18, lw=0)
    ax.plot(GRID, smooth(x, y, e), color=colour, lw=2.6, label='Hosts (%d)' % len(d))
    ax.plot(GRID, aligned_prediction(group, 1.0), color='k', lw=1.8, label='Aligned, $\\beta=1$')
    ax.plot(GRID, aligned_prediction(group, 0.65), color='k', lw=1.8, ls=(0, (5, 2)), label='Aligned, $\\beta=0.65$')
    ax.axhline(0, color='0.5', lw=1.0, ls=(0, (1, 2)))
    ax.set_xlim(20, 90)
    ax.set_xticks([20, 30, 45, 60, 75, 90])
    ax.set_ylim(-0.17, 0.12)
    ax.set_xlabel('Orbital inclination (deg)')
    ax.text(0.96, 0.05, title, transform=ax.transAxes, ha='right', va='bottom', color='k', fontsize=18)
    if k == 0:
        # legend only for the aligned-spin curves, in the left panel
        lines = [line for line in ax.get_lines() if line.get_label().startswith('Aligned')]
        ax.legend(handles=lines, loc='upper left', frameon=False, fontsize=15)
axes[0].set_ylabel('Modulation amplitude relative to\nmatched field stars (dex)')
out = str(OUT / 'fig_amplitude_cjbd')
fig.savefig(out + '.pdf', bbox_inches='tight')
fig.savefig(out + '.png', bbox_inches='tight', dpi=150)
print('saved', out)
