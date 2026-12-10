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

from common import DATA, OUT, PROT_MIN, groups, amplitude_hosts, kept_if_detected, quality_bad, selection_covariates, selection_medians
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
    """Gaussian-kernel mean; each host is spread over its inclination uncertainty (width sqrt(WIDTH^2 + e^2))."""
    width = np.sqrt(WIDTH ** 2 + e ** 2)
    w = np.exp(-0.5 * ((g[:, None] - x[None, :]) / width[None, :]) ** 2) / width[None, :]
    return (w * y[None, :]).sum(axis=1) / w.sum(axis=1)


def aligned_prediction(group, beta, n_rep=200, n_field=200):
    """Smoothed amplitude residual expected for perfectly aligned spins (selection model of the group)."""
    hosts = G[group][~quality_bad(G[group])].reset_index(drop=True)        # as in code/12_simulate_slopes.py
    nu = selection_medians(group, beta)
    n = len(hosts)
    fit = hosts[kept_if_detected(hosts) & ~((hosts.rot_detected == 1) & (hosts.prot < PROT_MIN))]      # the hosts of the selection fit, which standardises v_tan the same way
    cov = selection_covariates(hosts)
    vel = np.nan_to_num((hosts.vtan.values - np.nanmean(fit.vtan.values)) / np.nanstd(fit.vtan.values))
    mean0 = cov @ np.array([nu['g%d' % k] for k in range(cov.shape[1])])
    s = np.exp(nu['log_s'])
    p_active = 1.0 / (1.0 + np.exp(-(nu['a0'] + nu['a1'] * vel)))
    level = np.interp(hosts.t4_Tmag.values, THR['tmag'], THR['log_amp'])
    # matched field stars: isotropic spins with the same covariates, median log amplitude of those detected (the data use the
    # median of the matched field rotators, code/03_build_sample.py)
    cos_f = rng.uniform(0, 1, (n, n_field))
    y_f = mean0[:, None] + beta * np.log10(np.clip(np.sqrt(1 - cos_f ** 2), 1e-3, 1)) + s * rng.normal(size=(n, n_field))
    det_f = y_f > level[:, None]
    with np.errstate(all='ignore'), __import__('warnings').catch_warnings():
        __import__('warnings').simplefilter('ignore', RuntimeWarning)
        field_median = np.nanmedian(np.where(det_f, y_f, np.nan), axis=1)
    kept = kept_if_detected(hosts).values      # the quality rules, as in the main simulations (code/12_simulate_slopes.py)
    folded = np.minimum(hosts.inclination.values, 180 - hosts.inclination.values)
    err = hosts.inclination_error.fillna(0).values
    xs, rs, es = [], [], []
    for _ in range(n_rep):
        i_true = np.deg2rad(hosts.inclination.values + hosts.inclination_error.fillna(0).values * rng.normal(size=n))
        y = mean0 + beta * np.log10(np.clip(np.abs(np.sin(i_true)), 1e-3, 1)) + s * rng.normal(size=n)
        det = (rng.random(n) < p_active) & (y > level) & det_f.any(axis=1) & kept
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
