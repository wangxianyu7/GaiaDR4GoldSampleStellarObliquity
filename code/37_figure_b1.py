"""Figure B1: dependence of the obliquity dispersion of giant planets and brown dwarfs on model choices.
The slope variants are in Table B1; this figure shows only the dispersion.
(a) discrete choices: median and 68% interval for beta = 1; (b) amplitude exponent beta; (c) known-truncation margin.
Reads outputs/ only."""
import json

import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from scipy.stats import gaussian_kde

plt.rcParams.update({'font.size': 7.5, 'axes.labelsize': 7.5, 'xtick.labelsize': 7, 'ytick.labelsize': 7,
                     'font.family': 'serif', 'mathtext.fontset': 'cm'})
from common import OUT                     # release outputs/


def J(name):
    """Read a JSON file from outputs/.

    Parameters
    ----------
    name : str
        Path relative to outputs/, e.g. 'dispersion.json'.

    Returns
    -------
    dict
        The parsed JSON.
    """
    return json.loads((OUT / name).read_text())


D, JB, KT = J('dispersion.json'), J('joint_beta_sigma.json'), J('known_truncation.json')['cuts']
DC = J('detection_coupling.json')['models']
FID = D['q_below_0.1_beta1.00']['FW']
FINE = np.linspace(0.05, 180, 3600)
FW = (1 + (1 / np.deg2rad(FINE) ** 2) ** 2) ** -0.75 * 2 / np.deg2rad(FINE) ** 3


def post_from_sims(name):
    """Dispersion summary from a file of simulated slopes, with the Fabrycky & Winn (2009) prior.

    The likelihood is a KDE of the simulated slopes at the observed slope, linearly interpolated onto FINE.

    Parameters
    ----------
    name : str
        File name in outputs/sims/, e.g. 'slopes_q_below_0.1_beta1.00_marg.json'.

    Returns
    -------
    dict
        median, lo68, hi68 and up95 of sigma, in deg.
    """
    d = J('sims/' + name)
    keys = sorted([k for k in d['sims'] if k != 'iso'], key=float)
    sig = np.array([float(k) for k in keys])
    like = np.array([gaussian_kde(np.asarray(d['sims'][k]))(d['observed'])[0] for k in keys])
    p = np.interp(FINE, sig, like) * FW
    c = np.cumsum(p) / p.sum()
    return {k: float(FINE[np.argmax(c >= v)]) for k, v in (('median', .5), ('lo68', .16), ('hi68', .84), ('up95', .95))}


rows = [
    ('Adopted analysis (212 hosts)', FID, 'main'),
    ('Model choices', None, 'header'),
    ('Uniform prior on $\\sigma$', D['q_below_0.1_beta1.00']['uniform'], 'filled'),
    ('Selection model marginalized', post_from_sims('slopes_q_below_0.1_beta1.00_marg.json'), 'filled'),
    ('Detected-star reference', D['detref_q_below_0.1_beta1.00']['FW'], 'filled'),
    ('Detection vs inclination, activity', DC['detact']['dispersion'], 'filled'),
    ('Detection vs inclination, threshold', DC['detthr']['dispersion'], 'filled'),
    ('Other samples, estimators', None, 'header'),
    ('$e<0.4$ (84 hosts)', D['ecc_low_q_below_0.1_beta1.00']['FW'], 'open'),
    ('$e\\geq0.4$ (128 hosts)', D['ecc_high_q_below_0.1_beta1.00']['FW'], 'open'),
    ('Within-host adjustment, linear$^\\ast$', D['alt_slope_q_below_0.1_beta1.00_hosts_linear']['FW'], 'grey'),
    ('Within-host adjustment, quadr.$^\\ast$', D['alt_slope_q_below_0.1_beta1.00_hosts_quadratic']['FW'], 'grey'),
]
BLUE, RED, GREY = '#2166ac', '#d6604d', '0.55'
fig = plt.figure(figsize=(7.2, 2.85))
ax = fig.add_axes([0.285, 0.17, 0.19, 0.8])
n = len(rows)
y = np.arange(n)[::-1]
ax.axvspan(FID['lo68'], FID['hi68'], color=BLUE, alpha=0.12, lw=0)
for yy, (label, r, kind) in zip(y, rows):
    if kind == 'header':
        ax.text(-0.04, yy, label, transform=ax.get_yaxis_transform(), ha='right', va='center', fontsize=7.5, weight='bold')
        continue
    color = {'main': BLUE, 'grey': GREY}.get(kind, 'k')
    face = 'white' if kind in ('open', 'grey') else color
    ax.plot([r['lo68'], r['hi68']], [yy, yy], color=color, lw=1.8, solid_capstyle='butt')
    ax.plot(r['median'], yy, 'o', color=color, mfc=face, mec=color, ms=3.8)
    ax.text(-0.04, yy, label, transform=ax.get_yaxis_transform(), ha='right', va='center', fontsize=7.2)
ax.set_yticks([])
ax.set_ylim(-0.7, n - 0.3)
ax.set_xlim(0, 40)
ax.set_xlabel(r'(a) Obliquity dispersion $\sigma$ (deg)')
for sp in ('top', 'right', 'left'):
    ax.spines[sp].set_visible(False)

axb = fig.add_axes([0.56, 0.17, 0.18, 0.75])
betas = [0.40, 0.65, 1.00, 1.20]
bd = [JB['q_below_0.1']['fixed_beta_%.2f' % b] for b in betas]
axb.fill_between(betas, [d['sigma_lo68'] for d in bd], [d['sigma_hi68'] for d in bd], color=BLUE, alpha=0.18, lw=0, label='68%')
axb.plot(betas, [d['sigma_median'] for d in bd], 'o-', color=BLUE, ms=3.5, label='median')
axb.axvline(1.0, color='k', lw=0.6, ls=':')
axb.set_xlabel(r'(b) Amplitude exponent $\beta$')
axb.set_ylabel(r'$\sigma$ (deg)')
axb.legend(fontsize=6.5, loc='upper left', frameon=False)

axc = fig.add_axes([0.8, 0.17, 0.18, 0.75])
cuts = [0.0, 0.2, 0.3, 0.4, 0.5]
cd = [FID] + [KT['%.1f' % c]['beta1.00']['FW'] for c in cuts[1:]]
axc.fill_between(cuts, [d['lo68'] for d in cd], [d['hi68'] for d in cd], color=BLUE, alpha=0.18, lw=0)
axc.plot(cuts, [d['median'] for d in cd], 'o-', color=BLUE, ms=3.5)
axc.set_xlabel(r'(c) Truncation margin $\Delta$ (dex)')
axc.set_xticks(cuts)
axc.set_xlim(-0.08, 0.62)
for a in (axb, axc):
    a.set_ylim(0, 40)
    for sp in ('top', 'right'):
        a.spines[sp].set_visible(False)
out = OUT / 'fig_dispersion_dependence.pdf'
fig.savefig(out)
fig.savefig(out.with_suffix('.png'), dpi=200)
print('written', out)
