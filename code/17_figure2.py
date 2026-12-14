"""Figure 2. Left: amplitude slope against mass ratio, in equal-count bins within each group (2 giant-planet bins,
2 brown-dwarf bins, 1 stellar-companion bin; bins never cross a group boundary; two rather than three giant-planet bins since
2026-12-10, because the low middle bin of three was not robust to the binning), with the standard deviation of 300 bootstrap
resamples. Right: posterior of the obliquity dispersion of the three groups and of the giant planets and brown dwarfs together (dashed black; beta = 1, prior of Fabrycky & Winn 2009), computed
as in 13_dispersion.py, with the medians and 68% intervals of Table 1 read from outputs/dispersion.json.
Writes outputs/fig_slope_vs_q.pdf and outputs/figure2.json. Run from the top-level directory after 13_dispersion.py:  python code/17_figure2.py"""
import os
import shutil

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import json
from pathlib import Path
from scipy.interpolate import PchipInterpolator
from scipy.ndimage import gaussian_filter1d
from scipy.stats import gaussian_kde

from common import OUT, Q_GP, Q_STARS, amplitude_hosts, groups, load_sample, save_json, theil_sen

G = groups(load_sample())
d = pd.concat([amplitude_hosts(G[k]) for k in ('giant_planets', 'brown_dwarfs', 'stellar_companions')])
d = d.sort_values('q').reset_index(drop=True)
x = d.log_sin_i.values
y = d.amp_resid.values
q = d.q.values
rng = np.random.default_rng(0)


def bootstrap_sd(idx, n_boot=300):
    """Standard deviation of the Theil-Sen amplitude slope over bootstrap resamples of one mass-ratio bin.

    Parameters
    ----------
    idx : ndarray of int
        Row indices of the bin in the pooled arrays x (log10 sin i) and y (amplitude residual, dex).
    n_boot : int
        Number of bootstrap resamples.

    Returns
    -------
    float
        Standard deviation of the bootstrap slopes, in dex per dex of sin i.
    """
    slopes = []
    for _ in range(n_boot):
        pick = rng.choice(idx, len(idx))
        slopes.append(theil_sen(x[pick], y[pick]))
    return float(np.std(slopes))


rows = []
for q_low, q_high, n_bins in ((0.0, Q_GP, 2), (Q_GP, Q_STARS, 2), (Q_STARS, 1.0, 1)):
    members = np.where((q >= q_low) & (q < q_high))[0]
    for idx in np.array_split(members, n_bins):
        row = {'q_median': float(np.median(q[idx])), 'q_min': float(q[idx].min()), 'q_max': float(q[idx].max()), 'n': int(len(idx)),
               'slope': float(theil_sen(x[idx], y[idx])), 'slope_sd': bootstrap_sd(idx)}
        rows.append(row)
        print('q %.4f-%.4f  N %3d  slope %.2f +/- %.2f' % (row['q_min'], row['q_max'], row['n'], row['slope'], row['slope_sd']))
save_json('figure2.json', rows)

BLUE = '#2166ac'
PURPLE = '#7b3294'
RED = '#d6604d'
TINT = 0.16               # strength of the tinted regions in the left-hand panel
SOFT = 0.55               # share of the group colour in the curves of the right-hand panel, the rest is white
TRAPEZOID = getattr(np, 'trapezoid', None) or np.trapz      # numpy >= 2 renamed trapz
FINE = np.linspace(0.05, 180, 3600)
KAPPA = 1.0 / np.deg2rad(FINE) ** 2
PRIOR = (1 + KAPPA ** 2) ** -0.75 * 2.0 / np.deg2rad(FINE) ** 3          # Fabrycky & Winn (2009), as in 13_dispersion.py


def soft(colour):
    """Mix a group colour with white, SOFT parts colour to 1 - SOFT parts white.

    Parameters
    ----------
    colour : str
        Matplotlib colour, e.g. '#2166ac'.

    Returns
    -------
    tuple of float
        RGB triple in 0-1.
    """
    rgb = np.array(matplotlib.colors.to_rgb(colour))
    return tuple(SOFT * rgb + (1 - SOFT))


def interval_text(median, upper, lower):
    """Format a median and 68% interval as in the text, a symmetric one as +/-.

    Parameters
    ----------
    median, upper, lower : int
        Median and the upper and lower distances to the 68% bounds, in deg.

    Returns
    -------
    str
        LaTeX string such as '$12^{+5}_{-4}\\,^\\circ$'.
    """
    if upper == lower:
        return r'$%d^\circ\pm%d^\circ$' % (median, upper)
    return r'$%d^{+%d}_{-%d}\,^\circ$' % (median, upper, lower)


def posterior(name):
    """Posterior density of the obliquity dispersion for beta = 1, as in 13_dispersion.py.

    The likelihood is a KDE of the simulated slopes at the observed slope, interpolated and lightly smoothed for display,
    times the Fabrycky & Winn (2009) prior.

    Parameters
    ----------
    name : str
        Group key, e.g. 'giant_planets' or 'q_below_0.1', naming outputs/sims/slopes_<name>_beta1.00.json.

    Returns
    -------
    ndarray, shape (len(FINE),)
        Density on FINE (sigma in deg), normalised to unit area per deg.
    """
    d = json.loads(Path(OUT / 'sims' / ('slopes_%s_beta1.00.json' % name)).read_text())
    keys = sorted([k for k in d['sims'] if k != 'iso'], key=float)
    sigma = np.array([float(k) for k in keys])
    likelihood = np.array([gaussian_kde(np.asarray(d['sims'][k]))(d['observed'])[0] for k in keys])
    # the simulations are on a grid of 2 deg or coarser: a smooth interpolant and a light smoothing (1.5 deg), for display only
    smooth = gaussian_filter1d(np.clip(PchipInterpolator(sigma, likelihood)(np.clip(FINE, sigma[0], sigma[-1])), 0, None), 1.5 / (FINE[1] - FINE[0]))
    density = smooth * PRIOR
    return density / TRAPEZOID(density, FINE)


# same style as Figure 1: LaTeX with bold Computer Modern when latex is installed, matplotlib's mathtext otherwise
os.environ['PATH'] = os.environ['PATH'] + os.pathsep + '/Library/TeX/texbin'     # MacTeX, when not already on the PATH
plt.rcParams.update({'font.size': 17, 'font.family': 'serif', 'font.weight': 'bold', 'axes.labelweight': 'bold', 'axes.labelsize': 17,
                     'xtick.labelsize': 17, 'ytick.labelsize': 17, 'xtick.direction': 'in', 'ytick.direction': 'in', 'axes.linewidth': 1.3})
if shutil.which('latex'):
    plt.rcParams.update({'text.usetex': True, 'text.latex.preamble': r'\usepackage{bm}\renewcommand{\seriesdefault}{\bfdefault}\boldmath'})
else:
    plt.rcParams.update({'font.serif': ['cmr10'], 'mathtext.fontset': 'cm', 'axes.formatter.use_mathtext': True})
GAP = ': '      # between the group name and its dispersion
YMIN = -0.24
YMAX = 1.55
XMIN = 0.0025
XMAX = q.max() * 1.35
GROUPS = (('giant_planets', BLUE, 'Giant planets', XMIN, Q_GP), ('brown_dwarfs', PURPLE, 'Brown dwarfs', Q_GP, Q_STARS), ('stellar_companions', RED, 'Stellar companions', Q_STARS, XMAX))
# the width of Figure 1, so that the text has the same size in print
fig, (left, right) = plt.subplots(1, 2, figsize=(17, 5.27), gridspec_kw={'wspace': 0.035, 'width_ratios': [1.0, 0.72]})

# ---- left: slope against mass ratio ----
for name, colour, label, lo, hi in GROUPS:
    left.axvspan(lo, hi, color=colour, alpha=TINT, lw=0)
for row in rows:
    xerr = [[row['q_median'] - row['q_min']], [row['q_max'] - row['q_median']]]
    left.errorbar([row['q_median']], [row['slope']], [row['slope_sd']], xerr=xerr, fmt='none', ecolor='silver', elinewidth=1.8, capsize=4, capthick=1.8, zorder=3)
    left.plot([row['q_median']], [row['slope']], 'o', mfc='silver', mec='k', mew=1.125, ms=9.5, zorder=4)
left.axhline(0, color='k', lw=1, ls=(0, (4, 3)))
left.axvline(Q_GP, color='0.4', lw=1, ls=':')
left.axvline(Q_STARS, color='0.4', lw=1, ls=':')
left.set_xscale('log')
left.set_xlim(XMIN, XMAX)
left.set_ylim(YMIN, YMAX)
left.set_yticks([0.0, 0.5, 1.0, 1.5])
left.set_xlabel('Companion-to-host mass ratio $q$')
left.set_ylabel('Amplitude slope')

# ---- right: posterior of the obliquity dispersion ----
table = json.loads(Path(OUT / 'dispersion.json').read_text())
top = 0.0
for row_number, (name, colour, label, lo, hi) in enumerate(GROUPS):
    density = posterior(name)
    right.plot(FINE, density, color=soft(colour), lw=3.0, zorder=3 - row_number)
    top = max(top, density.max())
    values = table['%s_beta1.00' % name]['FW']
    median = int(np.floor(values['median'] + 0.5))          # rounded half up, as in Table 1
    upper = int(np.floor(values['hi68'] + 0.5)) - median
    lower = median - int(np.floor(values['lo68'] + 0.5))
    text = '%s%s%s' % (label, GAP, interval_text(median, upper, lower))
    right.text(0.97, 0.93 - 0.115 * row_number, text, color=colour, fontsize=15, ha='right', va='center', transform=right.transAxes)
# giant planets and brown dwarfs together (the result quoted in the abstract), in black
density = posterior('q_below_0.1')
right.plot(FINE, density, color='k', lw=1.8, ls=(0, (5, 2)), zorder=4)
top = max(top, density.max())
values = table['q_below_0.1_beta1.00']['FW']
median = int(np.floor(values['median'] + 0.5))
upper = int(np.floor(values['hi68'] + 0.5)) - median
lower = median - int(np.floor(values['lo68'] + 0.5))
right.text(0.97, 0.93 - 0.115 * len(GROUPS), r'Both below $q=0.1$' + GAP + interval_text(median, upper, lower), color='k', fontsize=15,
           ha='right', va='center', transform=right.transAxes)
right.set_xlim(0, 120)
right.set_ylim(0, top * 1.12)
right.set_yticks([])
right.set_xlabel(r'Obliquity dispersion $\sigma$ (deg)')
right.yaxis.set_label_position('right')
right.set_ylabel('Posterior probability', rotation=270, labelpad=24)
fig.savefig(OUT / 'fig_slope_vs_q.pdf', bbox_inches='tight')
fig.savefig(OUT / 'fig_slope_vs_q.png', dpi=150, bbox_inches='tight')
print('written outputs/fig_slope_vs_q.pdf')
