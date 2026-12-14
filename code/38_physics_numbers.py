"""Section 5.2 and the Summary: quantities for the formation discussion.
(1) Tidal realignment time for convective envelopes, tau_CE = 1e10 yr q^-2 (a/R / 40)^6 (Albrecht et al. 2012, Zahn 1977),
    for every host of the amplitude test; R from M^0.8 (main-sequence K dwarfs).
(2) Sample size needed for a 3 sigma and 5 sigma contrast if the true contrast equals the observed one: the significance
    scales as sqrt(N), so the factor is (z / z_obs)^2.
Writes outputs/physics_numbers.json.  Run from the top-level directory:  python code/38_physics_numbers.py"""
import json

import numpy as np
from scipy.stats import norm

from common import MJ_PER_MSUN, OUT, amplitude_hosts, groups, save_json

out = {'tidal': {}, 'power': {}}

G = groups()
for name in ('giant_planets', 'brown_dwarfs', 'stellar_companions'):
    h = amplitude_hosts(G[name])
    m1 = h.m1_g_rp_eem.values
    a_au = ((m1 + h.m2_dark.values / MJ_PER_MSUN) * (h.period.values / 365.25) ** 2) ** (1 / 3)
    a_over_r = a_au * 215.03 / m1 ** 0.8
    tau = 1e10 * h.q.values ** -2 * (a_over_r / 40) ** 6
    out['tidal'][name] = {'log10_tau_min': float(np.log10(tau.min())), 'log10_tau_median': float(np.log10(np.median(tau))),
                          'a_over_r_median': float(np.median(a_over_r))}
    print('%-20s a/R median %.0f | log10 tau_CE (yr): median %.1f, minimum %.1f' % (name, np.median(a_over_r), np.log10(np.median(tau)), np.log10(tau.min())))

adj = json.loads((OUT / 'adjustment.json').read_text())['difference_q01']
z = float(norm.isf(adj['p_one_sided']))
z_slope = adj['difference'] / adj['null_sd']        # the more conservative of the two significances, used in the text
out['power'] = {'z_observed': z, 'factor_3sigma': float((3 / z) ** 2), 'factor_5sigma': float((5 / z) ** 2),
                'z_slope_over_sd': z_slope, 'factor_3sigma_slope': float((3 / z_slope) ** 2)}
print('contrast %.2f sigma (p-value), %.2f sigma (difference / null sd): sample factor for 3 sigma %.1f or %.1f' % (
    z, z_slope, (3 / z) ** 2, (3 / z_slope) ** 2))
save_json('physics_numbers.json', out)
print('written outputs/physics_numbers.json')
