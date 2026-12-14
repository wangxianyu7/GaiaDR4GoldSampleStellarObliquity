"""Table B1 of the journal version (sensitivity of the amplitude slopes), from outputs/bias_tests.json.
Layout: Case number, analysis, host counts (GP/BD/SC), slopes of GP, BD, q<0.1 and SC with the permutation significance,
and the contrast q<0.1 minus SC. The adopted row takes the Table 1 slopes (slopes.json) and the Section 4.3 contrast
(adjustment.json). Writes outputs/table_bias.tex.  Run from the top-level directory:  python code/34_table_bias.py"""
import json

import numpy as np
from scipy.stats import norm

from common import OUT, amplitude_hosts, groups

NAMES = ('giant_planets', 'brown_dwarfs', 'q_below_0.1', 'stellar_companions')
HEADS = {'Method': 'Analysis method', 'Observations': 'Observations', 'Host sample': 'Host sample'}
LABELS = {
    'Adopted analysis': 'Adopted analysis',
    'Permutation without significance bins': 'Unstratified permutation',
    'Permutation within bins of T magnitude': 'Permutation within bins of $T$',
    'Within-host linear adjustment': 'Within-host adjustment, linear',
    'Within-host quadratic adjustment': 'Within-host adjustment, quadratic',
    'Within-host linear, without significance bins': 'Within-host linear, no significance bins',
    'Raw amplitude, no reference': 'Raw amplitude, no reference',
    'Least-squares slope': 'Least-squares slope',
    'Period dependence of the residual removed': 'Residual period trend removed',
    'Field-star reference within 5 deg': 'Field-star reference within $5^\\circ$',
    'Stricter dark-companion classification': 'Stricter dark-companion cut',
    'Inclination uncertainty < 20 deg': 'Inclination uncertainty $<20^\\circ$',
    'Inclination uncertainty < 10 deg': 'Inclination uncertainty $<10^\\circ$',
    'Resolved wide binaries kept': 'Resolved wide binaries kept',
    'Hosts with 0.08 <= q < 0.12 removed': 'Hosts with $0.08\\leq q<0.12$ removed',
    'Contamination ratio below 0.1': 'Contamination ratio $<0.1$',
    'Hosts fainter than T = 10': 'Hosts fainter than $T=10$',
    'Rotation period < 12 d': 'Rotation period $<12$\\,d',
    'Consistent sector periods': 'Consistent sector periods',
    'Rotation periods < 5 d removed': 'Rotation periods $<5$\\,d removed',
    'Known truncation, 0.3 dex': 'Known truncation, $\\Delta=0.3$\\,dex',
    'Gaia DR4 epoch photometry': '\\gaia\\ DR4 epoch photometry$^{a}$',
    'Orbital inclination above 45 deg': 'Orbital inclination $>45^\\circ$',
    'Teff below median': '$T_{\\rm eff}$ below median',
    'Teff above median': '$T_{\\rm eff}$ above median',
    'T magnitude below median': '$T$ below median',
    'T magnitude above median': '$T$ above median',
    'Rotation period below median': 'Rotation period below median',
    'Rotation period above median': 'Rotation period above median',
    '[M/H] below median': '{[M/H]} below median',
    '[M/H] above median': '{[M/H]} above median',
    'Eccentricity < 0.4': '$e<0.4$',
    'Eccentricity >= 0.4': '$e\\geq0.4$',
    'Matched to stellar-companion hosts': 'Matched to SC hosts$^{b}$',
    'Searched field stars within 2.5 deg': 'Searched field stars, scale $2.5^\\circ$',
    'Searched field stars within 5.0 deg': 'Searched field stars, scale $5^\\circ$',
    'Field rotators matched as the reference': 'Rotators matched as the reference',
    'Field rotators matched as the reference, within 5 deg': 'Reference-matched rotators within $5^\\circ$',
}


def cell(r):
    """Format one group's slope as a Table B1 cell, slope +/- sd and the significance in parentheses.

    Parameters
    ----------
    r : dict or None
        Test result with slope and sd (dex per dex of sin i) and optionally sigma. None or empty gives no data.

    Returns
    -------
    str
        LaTeX cell, e.g. '$0.52\\pm0.18$ ($2.9$)', or '\\nodata'.
    """
    if not r:
        return '\\nodata'
    tail = '' if r.get('sigma') is None else ' ($%.1f$)' % (round(r['sigma'], 1) + 0.0)
    return '$%.2f\\pm%.2f$%s' % (round(r['slope'], 2) + 0.0, r['sd'], tail)      # + 0.0 avoids -0.00


def diff(r):
    """Format the contrast q<0.1 minus SC as a Table B1 cell.

    Parameters
    ----------
    r : dict or None
        Label-permutation result with value, sd and p_one_sided. None gives no data.

    Returns
    -------
    str
        LaTeX cell 'value +/- sd (sigma)', the one-sided p converted to an equivalent Gaussian sigma, or '\\nodata'.
    """
    return '$%.2f\\pm%.2f$ ($%.1f$)' % (r['value'], r['sd'], norm.isf(r['p_one_sided'])) if r else '\\nodata'


def matched_split():
    """GP/BD composition of the q<0.1 hosts matched to the stellar-companion hosts (Table B1, note b).

    Uses the same matching as code/33_bias_tests.py: the two nearest q<0.1 hosts to each SC host in standardised
    Teff, T magnitude and log P, with replacement.

    Returns
    -------
    tuple of int
        (number of distinct matched GP hosts, number of distinct matched BD hosts, number of SC hosts).
    """
    G = groups()
    cols = ['tars_teff', 'tars_Tmag', 'log_prot']
    ref = amplitude_hosts(G['q_below_0.1']).dropna(subset=cols).reset_index(drop=True)
    sc = amplitude_hosts(G['stellar_companions']).dropna(subset=cols)
    mu, sd = ref[cols].mean(), ref[cols].std()
    dist = np.sqrt(((((sc[cols] - mu) / sd).values[:, None, :] - ((ref[cols] - mu) / sd).values[None]) ** 2).sum(-1))
    m = ref.iloc[np.argsort(dist, axis=1)[:, :2].ravel()].drop_duplicates('source_id')
    return int((m.q < 0.0276).sum()), int((m.q >= 0.0276).sum()), int(len(sc))


d = json.loads((OUT / 'bias_tests.json').read_text())
ref = json.loads((OUT / 'adjustment.json').read_text())['difference_q01']
d['rows'][0]['diff_q_sc'] = {'value': ref['difference'], 'sd': ref['null_sd'], 'p_one_sided': ref['p_one_sided']}
main = json.loads((OUT / 'slopes.json').read_text())
for k in NAMES:
    m = main['main_' + k]
    d['rows'][0][k] = {'n': m['N_amp'], 'slope': m['slope'], 'sd': m['perm_sd'], 'sigma': m['sigma']}
base_n = tuple(d['rows'][0][k]['n'] for k in ('giant_planets', 'brown_dwarfs', 'stellar_companions'))

lines = [
    '\\begin{deluxetable}{clcccccc}',
    '\\tablecaption{Amplitude slopes and their contrasts under changes in the analysis method, the observations, and the host sample\\label{tab:bias}}',
    '\\tabletypesize{\\scriptsize\\setlength{\\tabcolsep}{2pt}}',
    '\\tablehead{\\colhead{Case} & \\colhead{Analysis} & \\colhead{$N$ (GP/BD/SC)} & \\colhead{GP} & \\colhead{BD} & \\colhead{$q<0.1$} & \\colhead{SC} & \\colhead{Contrast}}',
    '\\startdata',
]
case = 0
current = None
for row in d['rows']:
    case += 1
    if row['category'] in HEADS and row['category'] != current:
        current = row['category']
        lines.append('\\cutinhead{%s}' % HEADS[current])
    if row['label'] == 'Matched to stellar-companion hosts':
        n = '%d/%d/%d' % matched_split()
    else:
        counts = tuple((row[k] or {}).get('n') for k in ('giant_planets', 'brown_dwarfs', 'stellar_companions'))
        n = '---' if (case > 1 and counts == base_n and row['category'] == 'Method') else '%d/%d/%d' % counts
    lines.append('%d & %s & %s & %s & %s & %s & %s & %s \\\\' % (case, LABELS[row['label']], n, *(cell(row[k]) for k in NAMES), diff(row.get('diff_q_sc'))))
lines.append('\\cutinhead{Field-star controls (expected slope zero)}')
for e in d['controls']:
    case += 1
    n = '%d/%d/%d' % tuple(e[k]['n_hosts'] for k in ('giant_planets', 'brown_dwarfs', 'stellar_companions'))
    lines.append('%d & %s & %s & %s & %s & %s & %s & \\nodata \\\\' % (case, LABELS[e['label']], n, *(cell(e[k]) for k in NAMES)))
lines += [
    '\\enddata',
    '\\tablecomments{Theil--Sen slopes of the amplitude residual on $\\log_{10}\\sin i$ with the standard deviation of the stratified permutation null and, in parentheses, '
    'the permutation significance in units of $\\sigma$. Because the permuted slopes need not be centered on zero, the uncertainties and significances need not agree. '
    'GP, BD, and SC denote giant planets, brown dwarfs, and stellar companions. $N$ lists host counts in GP/BD/SC order. A dash denotes the Case 1 sample. '
    'For the controls, $N$ counts hosts, not matched field stars. The contrast gives the slope difference between the hosts below $q=0.1$ and the stellar companions, '
    'the standard deviation of a null in which the group labels of the pooled hosts are permuted, and in parentheses the one-sided permutation probability expressed as an '
    'equivalent Gaussian significance in units of $\\sigma$. Medians are those of all 301 hosts. Field-star controls assign the orbital inclination of each host to eight '
    'matched field stars and give bootstrap uncertainties. Cases 35 and 36 use searched hosts passing the control quality cuts (Section~\\ref{sec:significance}).}',
    '\\tablenotetext{a}{Logarithmic rms of the $G$-band epoch photometry for the most active half of each population (Appendix~\\ref{app:gaia}).}',
    '\\tablenotetext{b}{The two hosts below $q=0.1$ nearest to each stellar-companion host in $T_{\\rm eff}$, $T$, and rotation period, matched with replacement, giving 107 distinct hosts.}',
    '\\end{deluxetable}',
]
(OUT / 'table_bias.tex').write_text('\n'.join(lines) + '\n')
print('written outputs/table_bias.tex (%d cases)' % case)
