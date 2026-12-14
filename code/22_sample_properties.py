"""Figure A1: host and orbit properties of the three groups, for the hosts in the amplitude test (Section 2.1, Appendix A).
Smoothed cumulative distributions, group medians with the central 68% range, and pairwise two-sample KS tests.
Run from the top-level directory:  python code/22_sample_properties.py --cdf   -> outputs/fig_sample_properties_cdf.pdf/.png, outputs/sample_properties.json
Without --cdf it draws histograms instead (not used in the paper)."""
import os
import shutil

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import sys

import numpy as np
from scipy.stats import ks_2samp, norm

from common import MJ_PER_MSUN, OUT, amplitude_hosts, groups, save_json

os.environ['PATH'] = os.environ['PATH'] + os.pathsep + '/Library/TeX/texbin'     # MacTeX, when not already on the PATH
plt.rcParams.update({'font.size': 17, 'font.family': 'serif', 'font.weight': 'bold', 'axes.labelweight': 'bold', 'axes.labelsize': 19,
                     'axes.linewidth': 1.1,
                     'xtick.direction': 'in', 'ytick.direction': 'in', 'xtick.top': True, 'ytick.right': True, 'savefig.dpi': 300})

if shutil.which('latex'):
    plt.rcParams.update({'text.usetex': True, 'text.latex.preamble': r'\usepackage{bm}\renewcommand{\seriesdefault}{\bfdefault}\boldmath'})
else:
    # without a TeX installation: matplotlib's own mathtext, Computer Modern
    plt.rcParams.update({'font.serif': ['cmr10'], 'mathtext.fontset': 'cm', 'axes.formatter.use_mathtext': True})

CUMULATIVE = '--cdf' in sys.argv      # cumulative distributions in place of histograms
G = groups()
# same colours as Figures 1 and 2
STYLES = [('giant_planets', 'Giant planets', '#2166ac', '-'), ('brown_dwarfs', 'Brown dwarfs', '#7b3294', '-'),
          ('stellar_companions', 'Stellar companions', '#d6604d', '-')]
PANELS = [('tars_teff', r'Host $T_{\rm eff}$ (K)', False), ('tars_Tmag', r'TESS magnitude', False), ('prot', r'Rotation period (d)', False),
          ('amp_pct', r'Modulation amplitude (\%)' if plt.rcParams['text.usetex'] else 'Modulation amplitude (%)', True),
          ('a_au', r'Semimajor axis (au)', False), ('eccentricity', r'Eccentricity', False), ('inc_folded', r'Orbital inclination (deg)', False),
          ('inclination_error', r'Inclination uncertainty (deg)', True)]

hosts = {}
for key, _, _, _ in STYLES:
    h = amplitude_hosts(G[key]).copy()
    h['a_au'] = ((h.m1_g_rp_eem + h.m2_dark / MJ_PER_MSUN) * (h.period / 365.25) ** 2) ** (1 / 3)
    hosts[key] = h

medians = {}
ks = {}
spreads = {}
LEFT_LIMIT = {'inclination_error': 0.08}     # axis extended to the left so that labels clear the curves
KS_LABEL_X = {}
P_SIGNIFICANT = 0.05     # KS p-values below this are printed in red
SHORT = {'giant_planets': 'GP', 'brown_dwarfs': 'BD', 'stellar_companions': 'SC'}
PAIRS = [(('giant_planets', 'GP'), ('brown_dwarfs', 'BD')), (('giant_planets', 'GP'), ('stellar_companions', 'SC')), (('brown_dwarfs', 'BD'), ('stellar_companions', 'SC'))]


def smoothed_cdf(values, low, high, log_scale):
    """Gaussian-kernel estimate of the cumulative distribution of one host property, for the --cdf panels.

    Parameters
    ----------
    values : ndarray, shape (n,)
        Property of the hosts of one group, in the units of the panel (e.g. K, mag, d, percent, au, deg).
    low, high : float
        Range of the evaluation grid, in the same units.
    log_scale : bool
        If True, the kernel and grid are in log10 of the property.

    Returns
    -------
    grid : ndarray, shape (300,)
        Evaluation points, in the units of values.
    cdf : ndarray, shape (300,)
        Cumulative fraction at each grid point.
    """
    # Gaussian-kernel estimate of the cumulative distribution (Silverman bandwidth), in the logarithm for the logarithmic panels
    v = np.log10(values) if log_scale else values
    lo, hi = (np.log10(low), np.log10(high)) if log_scale else (low, high)
    bandwidth = 1.06 * min(v.std(), (np.percentile(v, 75) - np.percentile(v, 25)) / 1.349) * len(v) ** -0.2
    grid = np.linspace(lo, hi, 300)
    cdf = norm.cdf((grid[:, None] - v[None, :]) / bandwidth).mean(axis=1)
    return (10 ** grid if log_scale else grid), cdf


fig, axes = plt.subplots(2, 4, figsize=(20, 8.4))
for ax, (column, label, log_scale) in zip(axes.ravel(), PANELS):
    everything = np.concatenate([hosts[key][column].values for key, _, _, _ in STYLES])
    low, high = everything.min(), everything.max()
    bins = np.logspace(np.log10(low), np.log10(high), 13) if log_scale else np.linspace(low, high, 13)
    for key, name, colour, line_style in STYLES:
        values = hosts[key][column].values
        weights = np.full(len(values), 1.0 / len(values))
        if CUMULATIVE:
            grid, smooth_cdf = smoothed_cdf(values, low, high, log_scale)
            ax.plot(grid, smooth_cdf, lw=2.4, color=colour, ls=line_style, label=name)
        else:
            ax.hist(values, bins=bins, weights=weights, histtype='step', lw=2.4, color=colour, ls=line_style, label=name)
        medians.setdefault(key, {})[column] = float(np.median(values))
    top = 1.05 if CUMULATIVE else ax.get_ylim()[1] * 1.12
    lines = []
    for (key_a, short_a), (key_b, short_b) in PAIRS:
        p_value = float(ks_2samp(hosts[key_a][column].values, hosts[key_b][column].values).pvalue)
        ks.setdefault(column, {})['%s-%s' % (short_a, short_b)] = p_value
        dash = '--' if plt.rcParams['text.usetex'] else '–'
        text = '%s%s%s: %s' % (short_a, dash, short_b, '$<$0.001' if p_value < 0.001 else '%.3f' % p_value if p_value < 0.01 else '%.2f' % p_value)
        lines.append((text, p_value < P_SIGNIFICANT))
    if CUMULATIVE:
        for row, (text, significant) in enumerate(reversed(lines)):
            ax.text(KS_LABEL_X.get(column, 0.62), 0.04 + 0.062 * row, text, transform=ax.transAxes, ha='left', va='bottom', fontsize=13, color='#d00000' if significant else 'k')
    ax.set_ylim(0, top)
    for row, (key, _, colour, _) in enumerate(STYLES):
        value = medians[key][column]
        low16, high84 = np.percentile(hosts[key][column].values, [16, 84])      # central 68% of the hosts
        spreads.setdefault(key, {})[column] = [float(low16), float(high84)]
        form = '%.0f' if value >= 1000 else '%.1f' if value >= 10 else '%.2f'
        text = '%s $=%s^{+%s}_{-%s}$' % (SHORT[key], form % value, form % (high84 - value), form % (value - low16))
        if CUMULATIVE:
            ax.text(0.04, 0.95 - 0.095 * row, text, transform=ax.transAxes, ha='left', va='top', fontsize=15, color='k')
        else:
            ax.plot([value], [0.97 * top], marker='v', ms=10, mfc=colour, mec='k', mew=1.0, ls='none', clip_on=False, zorder=5)
    if log_scale:
        ax.set_xscale('log')
    if CUMULATIVE and column in LEFT_LIMIT:
        ax.set_xlim(left=LEFT_LIMIT[column])        # room for the labels
    ax.set_xlabel(label)
for ax in axes[:, 0]:
    ax.set_ylabel('Cumulative fraction' if CUMULATIVE else 'Fraction of hosts')
fig.tight_layout(w_pad=1.2, h_pad=1.0)
handles, labels = axes[0, 0].get_legend_handles_labels()
fig.legend(handles, labels, frameon=False, fontsize=17, loc='lower center', bbox_to_anchor=(0.5, 0.965), ncol=3, handlelength=1.8)
NAME = 'fig_sample_properties_cdf' if CUMULATIVE else 'fig_sample_properties'
fig.savefig(OUT / (NAME + '.pdf'), bbox_inches='tight')
fig.savefig(OUT / (NAME + '.png'), dpi=150, bbox_inches='tight')
substellar = {column: float(np.median(np.concatenate([hosts['giant_planets'][column].values, hosts['brown_dwarfs'][column].values]))) for column, _, _ in PANELS}
counts = {key: int(len(hosts[key])) for key, _, _, _ in STYLES}
save_json('sample_properties.json', {'medians': medians, 'median_giant_planets_and_brown_dwarfs': substellar, 'counts': counts, 'central_68_percent': spreads, 'ks_p': ks})
print('Two-sample KS p-values (GP = giant planets, BD = brown dwarfs, SC = stellar companions)')
for column, _, _ in PANELS:
    print('   %-18s' % column, '  '.join('%s %.2g' % (pair, value) for pair, value in ks[column].items()))
for key, name, _, _ in STYLES:
    print('%-20s' % name, '  '.join('%s %.3g' % (column, medians[key][column]) for column, _, _ in PANELS))
print('written outputs/%s.pdf' % NAME)
