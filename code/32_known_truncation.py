"""Known truncation in place of the TESS detection model (journal version, Appendix).

Only hosts whose TARS log amplitude exceeds the TESS detection threshold (2.5th percentile of field amplitudes at their T mag) by
a margin of CUT dex are kept, in the data and in the simulations (12_simulate_slopes.py --cut CUT --tag cutCUT). Above this margin
the selection is a known truncation in amplitude, so the inferred dispersion no longer rests on how TARS detects rotation near its
threshold. For each margin: the hosts kept, the Theil-Sen slope with the stratified permutation test, the slope expected for aligned
spins, and the dispersion posterior (Fabrycky & Winn prior and uniform prior), for beta = 1 and 0.65.
Needs outputs/sims/slopes_q_below_0.1_beta*_cut*.json.  Writes outputs/known_truncation.json.
Run from the top-level directory:  python code/32_known_truncation.py"""
import json

import numpy as np

from common import DATA, OUT, amplitude_hosts, groups, permutation_test, save_json, strata_of

CUTS = (0.05, 0.1, 0.15, 0.2, 0.25, 0.3, 0.35, 0.4, 0.45, 0.5)   # the half steps only draw the curve of Figure B1
N_PERM = 1_000_000
THRESHOLD = json.loads((DATA / 'selection' / 'detection_threshold.json').read_text())['2.5']

from scipy.stats import gaussian_kde  # noqa: E402

FINE = np.linspace(0.05, 180, 3600)
KAPPA = 1.0 / np.deg2rad(FINE) ** 2
PRIOR = {'FW': (1 + KAPPA ** 2) ** -0.75 * 2.0 / np.deg2rad(FINE) ** 3, 'uniform': np.ones_like(FINE)}


def posterior(name, prior):
    """Dispersion posterior for one truncated-sample simulation file, as in 13_dispersion.py.

    KDE likelihood of the observed slope at each grid dispersion, interpolated in sigma onto FINE and times the prior.

    Parameters
    ----------
    name : str
        File name in outputs/sims/, e.g. 'slopes_q_below_0.1_beta1.00_cut0.3.json'.
    prior : str
        'FW' (Fabrycky & Winn 2009) or 'uniform' in sigma.

    Returns
    -------
    dict
        'median', 'lo68', 'hi68', 'up95' (deg), 'observed' (Theil-Sen slope) and 'aligned_slope' (mean simulated slope
        at sigma = 0).
    """
    d = json.loads((OUT / 'sims' / name).read_text())
    keys = sorted([k for k in d['sims'] if k != 'iso'], key=float)
    sig = np.array([float(k) for k in keys])
    like = np.array([gaussian_kde(np.asarray(d['sims'][k]))(d['observed'])[0] for k in keys])
    post = np.interp(FINE, sig, like) * PRIOR[prior]
    cdf = np.cumsum(post) / post.sum()
    q = lambda p: float(FINE[np.argmax(cdf >= p)])
    return {'median': q(0.5), 'lo68': q(0.16), 'hi68': q(0.84), 'up95': q(0.95), 'observed': d['observed'], 'aligned_slope': float(np.mean(d['sims']['0']))}


hosts = amplitude_hosts(groups()['q_below_0.1'])
margin = np.log10(hosts.amp_pct.values) - np.interp(hosts.t4_Tmag.values, THRESHOLD['tmag'], THRESHOLD['log_amp'])
out = {'margin_percentiles_5_25_50_75': [float(v) for v in np.percentile(margin, [5, 25, 50, 75])], 'cuts': {}}
for cut in CUTS:
    kept = hosts[margin > cut]
    t = permutation_test(kept.log_sin_i.values, kept.amp_resid.values, strata_of(kept.significance.values), n_perm=N_PERM, seed=318 + round(10 * cut) if round(100 * cut) % 10 == 0 else 400 + round(100 * cut))   # 0.2 -> 320, ..., 0.5 -> 323 as before
    row = {'n': int(len(kept)), 'slope': t['slope'], 'perm_sd': t['perm_sd'], 'sigma': t['sigma'], 'p': t['p']}
    for beta in ('1.00', '0.65'):
        name = 'slopes_q_below_0.1_beta%s_cut%g.json' % (beta, cut)
        if (OUT / 'sims' / name).exists():
            row['beta' + beta] = {prior: posterior(name, prior) for prior in ('FW', 'uniform')}
    out['cuts']['%g' % cut] = row
    b1 = row.get('beta1.00', {}).get('FW', {})
    print('cut %.1f dex: N %d, slope %.2f (%.1f sigma) | beta 1: aligned %.2f, sigma %.0f (68%% %.0f-%.0f), 95%% < %.0f' % (
        cut, row['n'], row['slope'], row['sigma'], b1.get('aligned_slope', np.nan), b1.get('median', np.nan), b1.get('lo68', np.nan),
        b1.get('hi68', np.nan), b1.get('up95', np.nan)))
save_json('known_truncation.json', out)
