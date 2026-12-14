"""Appendix B.3: dispersion when the detection of rotation is made to depend on the orbital inclination.

The adopted selection model predicts a detected-fraction difference between giant-planet hosts with orbital inclinations
above and below 60 deg far smaller than observed (Appendix A). Two couplings are added in code/12_simulate_slopes.py, with
strengths chosen so that the simulated difference matches the observed one:
  detact  logit of the probability that a host is active raised by 2.4 (sin i_orb - 0.75)   (--gamma_act 2.4)
  detthr  detection threshold lowered by 8 (sin i_orb - 0.75) dex                          (--gamma_thr 8)
Needs outputs/sims/fractions_giant_planets_beta1.00_{adopted,detact,detthr}.json and
outputs/sims/slopes_q_below_0.1_beta1.00{,_detact,_detthr}.json (see run_simulations.sh).
Writes outputs/detection_coupling.json.  Run from the top-level directory:  python code/35_detection_coupling.py"""
import json

import numpy as np
from scipy.stats import gaussian_kde

from common import OUT, save_json

FINE = np.linspace(0.05, 180, 3600)
KAPPA = 1.0 / np.deg2rad(FINE) ** 2
PRIOR = (1 + KAPPA ** 2) ** -0.75 * 2.0 / np.deg2rad(FINE) ** 3      # Fabrycky & Winn (2009), as code/13_dispersion.py


def posterior(name):
    """Dispersion posterior with the Fabrycky & Winn prior for one simulation file (Appendix B.3).

    Parameters
    ----------
    name : str
        File name in outputs/sims/, e.g. 'slopes_q_below_0.1_beta1.00_detact.json'.

    Returns
    -------
    dict
        'median', 'lo68', 'hi68', 'up95' (deg), 'observed' (Theil-Sen slope), and the mean simulated slopes
        'aligned_slope' (sigma = 0) and 'isotropic_slope'.
    """
    d = json.loads((OUT / 'sims' / name).read_text())
    keys = sorted([k for k in d['sims'] if k != 'iso'], key=float)
    sig = np.array([float(k) for k in keys])
    like = np.array([gaussian_kde(np.asarray(d['sims'][k]))(d['observed'])[0] for k in keys])
    post = np.interp(FINE, sig, like) * PRIOR
    cdf = np.cumsum(post) / post.sum()
    q = lambda p: float(FINE[np.argmax(cdf >= p)])
    return {'median': q(0.5), 'lo68': q(0.16), 'hi68': q(0.84), 'up95': q(0.95), 'observed': d['observed'],
            'aligned_slope': float(np.mean(d['sims']['0'])), 'isotropic_slope': float(np.mean(d['sims']['iso']))}


det = json.loads((OUT / 'detection_vs_inclination.json').read_text())['giant_planets_orbit_significance']
out = {'observed_fraction_difference': det['fraction_edge_on'] - det['fraction_face_on'], 'models': {}}
for tag, suffix in (('adopted', ''), ('detact', '_detact'), ('detthr', '_detthr')):
    f = json.loads((OUT / 'sims' / ('fractions_giant_planets_beta1.00_%s.json' % tag)).read_text())
    row = {'gamma_act': f['meta']['gamma_act'], 'gamma_thr': f['meta']['gamma_thr'],
           'fraction_difference_aligned': float(np.mean(f['sims']['0'])), 'fraction_difference_sigma14': float(np.mean(f['sims']['14'])),
           'dispersion': posterior('slopes_q_below_0.1_beta1.00%s.json' % suffix)}
    out['models'][tag] = row
    p = row['dispersion']
    print('%-8s simulated detected-fraction difference %.3f (aligned) %.3f (14 deg), observed %.3f | sigma %.1f (68%% %.1f-%.1f), 95%% < %.1f | slopes aligned %.2f, isotropic %.2f' % (
        tag, row['fraction_difference_aligned'], row['fraction_difference_sigma14'], out['observed_fraction_difference'], p['median'], p['lo68'], p['hi68'], p['up95'],
        p['aligned_slope'], p['isotropic_slope']))
save_json('detection_coupling.json', out)
print('written outputs/detection_coupling.json')
