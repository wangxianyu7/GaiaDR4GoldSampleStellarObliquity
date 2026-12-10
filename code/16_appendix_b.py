"""Appendix B: validation of the TARS rotation periods with transiting-planet hosts of small sky-projected obliquity.
SOCat (www.stellarobliquity.com, version of 2026 November 24, adopted rows), TARS tables for the SOCat hosts; hosts in binary or
multiple systems removed; |lambda| <= 20 deg. Prints the counts and ratios quoted in Appendix B and Section 2.2, and draws the figure.
Run from the top-level directory:  python code/16_appendix_b.py   -> outputs/fig_tars_vsini.pdf/.png, outputs/appendix_b.json"""
import os
import shutil

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

from common import DATA, OUT, save_json

SOCAT = DATA / 'socat' / 'stellarobliquity.csv'
VEQ_CONSTANT = 50.58           # km/s for R = 1 Rsun and P = 1 d
ALIGNED_MAX_DEG = 20.0
VSINI_RELIABLE = 3.0           # km/s
WITHIN = 0.30                  # ratio within 30% of unity


def symmetric_error(table, upper, lower):
    return (pd.to_numeric(table[upper], errors='coerce').abs() + pd.to_numeric(table[lower], errors='coerce').abs()) / 2.0


socat_raw = pd.read_csv(SOCAT, comment='#')
adopted = socat_raw[socat_raw.SOCatflag == 'y'].copy()
adopted['tic'] = pd.to_numeric(adopted.tic_id.astype(str).str.replace('TIC', '').str.strip(), errors='coerce')
lam = pd.to_numeric(adopted.pl_projobliq, errors='coerce').abs()
adopted['lam'] = np.where(lam > 180, 360 - lam, lam)
adopted['lam_err'] = symmetric_error(adopted, 'pl_projobliqerr1', 'pl_projobliqerr2')
adopted['vsini'] = pd.to_numeric(adopted.st_vsin, errors='coerce')
adopted['vsini_err'] = symmetric_error(adopted, 'st_vsinerr1', 'st_vsinerr2')
adopted['rstar'] = pd.to_numeric(adopted.st_rad, errors='coerce')
adopted['rstar_err'] = symmetric_error(adopted, 'st_raderr1', 'st_raderr2')
binary_flag = adopted.BinaryMultiStarFlag.astype(str).str.strip()
adopted['binary'] = adopted.BinaryMultiStarFlag.notna() & (binary_flag != '')
socat_hosts = adopted.sort_values(['hostname', 'lam_err'], na_position='last').drop_duplicates('hostname').reset_index(drop=True)

tars_searched = pd.read_csv(DATA / 'tars' / 'tars_t4_socat_hosts.csv').drop_duplicates('TICID')
tars_detected = pd.read_csv(DATA / 'tars' / 'tars_t2_socat_hosts.csv').drop_duplicates('TICID')
socat_hosts['searched'] = socat_hosts.tic.isin(tars_searched.TICID)
socat_hosts = socat_hosts.merge(tars_detected[['TICID', 'adopted_period', 'adopted_period_unc']], left_on='tic', right_on='TICID', how='left')
socat_hosts['detected'] = socat_hosts.adopted_period.notna()
socat_hosts['veq'] = VEQ_CONSTANT * socat_hosts.rstar / socat_hosts.adopted_period
socat_hosts['ratio'] = socat_hosts.vsini / socat_hosts.veq
socat_hosts['veq_relerr'] = np.sqrt((socat_hosts.rstar_err / socat_hosts.rstar) ** 2 + (socat_hosts.adopted_period_unc / socat_hosts.adopted_period) ** 2)

usable = socat_hosts[socat_hosts.detected & socat_hosts.vsini.notna() & socat_hosts.rstar.notna() & socat_hosts.lam.notna()]
single = usable[~usable.binary]
aligned = single[single.lam <= ALIGNED_MAX_DEG]
within = (aligned.ratio - 1).abs() <= WITHIN
reliable = aligned.vsini >= VSINI_RELIABLE
print('SOCat hosts %d, searched by TARS %d, rotation detected %d, with v sin i, R_star and lambda %d, single %d, |lambda| <= 20 deg %d' % (
    len(socat_hosts), socat_hosts.searched.sum(), socat_hosts.detected.sum(), len(usable), len(single), len(aligned)))
print('median ratio %.2f; within 30%%: %d of %d; with v sin i >= 3 km/s: %d of %d' % (aligned.ratio.median(), within.sum(), len(aligned), within[reliable].sum(), reliable.sum()))
print('ratio near 2 (1.5-2.5): %d; near 0.5 (0.375-0.625): %d' % (aligned.ratio.between(1.5, 2.5).sum(), aligned.ratio.between(0.375, 0.625).sum()))
# Figure of Appendix B
plt.rcParams.update(plt.rcParamsDefault)
# same style as Figure 1: the figure is drawn at 0.85 of the width of Figure 1, matching its 0.85 textwidth in the Letter
plt.rcParams.update({'font.family': 'serif', 'font.weight': 'bold', 'axes.labelweight': 'bold', 'axes.titleweight': 'bold',
                     'font.size': 17, 'axes.labelsize': 17, 'xtick.labelsize': 17, 'ytick.labelsize': 17,
                     'axes.linewidth': 1.1, 'axes.unicode_minus': False, 'savefig.dpi': 300})
os.environ['PATH'] = os.environ['PATH'] + os.pathsep + '/Library/TeX/texbin'     # MacTeX, when not already on the PATH
if shutil.which('latex'):
    plt.rcParams.update({'text.usetex': True, 'text.latex.preamble': r'\usepackage{bm}\renewcommand{\seriesdefault}{\bfdefault}\boldmath'})
else:
    plt.rcParams.update({'font.serif': ['cmr10'], 'mathtext.fontset': 'cm', 'axes.formatter.use_mathtext': True})

figure, (left, right) = plt.subplots(1, 2, figsize=(14.45, 6.2), gridspec_kw={'wspace': 0.25})
line = np.logspace(-0.5, 2.5, 50)
left.plot(line, 0.7 * line, color='0.4', ls='--', lw=1.6, zorder=0, label=r'$\pm30$\%' if plt.rcParams['text.usetex'] else r'$\pm30$%')
left.plot(line, 1.3 * line, color='0.4', ls='--', lw=1.6, zorder=0)
left.plot(line, line, 'k-', lw=1.8, label='1:1')
left.errorbar(aligned.veq, aligned.vsini, xerr=aligned.veq * aligned.veq_relerr, yerr=aligned.vsini_err, fmt='o', ms=9, color='#90b3d6',   # #2166ac at alpha 0.5 on white, opaque
              mec='k', mew=1.125, ecolor='0.6', elinewidth=1.5, capsize=0)
left.axhline(VSINI_RELIABLE, color='0.5', ls=':', lw=1.6)
left.set_xscale('log')
left.set_yscale('log')
left.set_xlim(0.5, 300)
left.set_ylim(0.5, 300)
left.set_yticks([1, 3, 10, 100])
left.set_yticklabels(['1', '3', '10', '100'])
left.set_xticks([1, 10, 100])
left.set_xticklabels(['1', '10', '100'])
left.set_xlabel(r'$2\pi R_\star/P_{\rm rot}$ (km s$^{-1}$)')
left.set_ylabel(r'$v\sin i_\star$ (km s$^{-1}$)')
left.legend(loc='upper left', fontsize=15, frameon=False)
left.text(0.96, 0.05, '(a)', transform=left.transAxes, ha='right', va='bottom', fontsize=18)

bins = np.logspace(np.log10(0.2), np.log10(5), 22)
right.axvline(0.7, color='0.4', ls='--', lw=1.6, zorder=0)
right.axvline(1.3, color='0.4', ls='--', lw=1.6, zorder=0)
right.hist(aligned.ratio, bins=bins, histtype='stepfilled', facecolor='#90b3d6', edgecolor='k', linewidth=1.5, zorder=3)
right.text(0.96, 0.95, '(b)', transform=right.transAxes, ha='right', va='top', fontsize=18)
right.set_xscale('log')
right.set_xlim(0.2, 5)
right.set_ylim(0, 11.5)
right.set_xticks([0.3, 0.5, 1, 2, 3])
right.set_xticklabels(['0.3', '0.5', '1', '2', '3'])
right.set_xlabel(r'$v\sin i_\star\,/\,(2\pi R_\star/P_{\rm rot})$')
right.set_ylabel('Number of hosts')
for axis in (left, right):
    axis.tick_params(which='both', direction='in', top=True, right=True, labelsize=17, width=1.1)
    axis.tick_params(which='major', length=7)
    axis.tick_params(which='minor', length=4)

figure.savefig(OUT / 'fig_tars_vsini.pdf', bbox_inches='tight')
figure.savefig(OUT / 'fig_tars_vsini.png', bbox_inches='tight')
save_json('appendix_b.json', {'socat_hosts': int(len(socat_hosts)), 'searched': int(socat_hosts.searched.sum()), 'detected': int(socat_hosts.detected.sum()),
                              'usable': int(len(usable)), 'single': int(len(single)), 'aligned': int(len(aligned)), 'median_ratio': float(aligned.ratio.median()),
                              'within30': int(within.sum()), 'reliable': int(reliable.sum()), 'within30_reliable': int(within[reliable].sum()),
                              'near2': int(aligned.ratio.between(1.5, 2.5).sum()), 'near_half': int(aligned.ratio.between(0.375, 0.625).sum())})
print('written outputs/fig_tars_vsini.pdf and outputs/appendix_b.json')
