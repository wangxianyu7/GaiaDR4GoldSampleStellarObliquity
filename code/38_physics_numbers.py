"""Section 5.2 and the Summary: quantities for the formation discussion.
(1) Mixture of isotropic spins and an aligned component (sigma_al = 10 deg): posterior of the isotropic fraction f
    (uniform prior on f, KDE likelihood of the observed slope as in code/13_dispersion.py) for q < 0.1 and for the stellar
    companions, beta = 1 and 0.65 (outputs/sims/slopes_*_mix.json from 12_simulate_slopes.py --mix).
(2) Tidal realignment time for convective envelopes, tau_CE = 1e10 yr q^-2 (a/R / 40)^6 (Albrecht et al. 2012, Zahn 1977),
    for every host of the amplitude test; R from M^0.8 (main-sequence K dwarfs).
(3) Sample size needed for a 3 sigma and 5 sigma contrast if the true contrast equals the observed one: the significance
    scales as sqrt(N), so the factor is (z / z_obs)^2.
Writes outputs/physics_numbers.json.  Run from the top-level directory:  python code/38_physics_numbers.py"""
import json

import numpy as np
from scipy.stats import gaussian_kde, norm

from common import MJ_PER_MSUN, OUT, amplitude_hosts, groups, save_json

FINE = np.linspace(0, 100, 2001)
out = {'mixture': {}, 'tidal': {}, 'power': {}}
for group in ('q_below_0.1', 'stellar_companions'):
    for beta in ('1.00', '0.65'):
        d = json.loads((OUT / 'sims' / ('slopes_%s_beta%s_mix.json' % (group, beta))).read_text())
        keys = sorted(d['sims'], key=float)
        f = np.array([float(k) for k in keys])
        like = np.array([gaussian_kde(np.asarray(d['sims'][k]))(d['observed'])[0] for k in keys])
        post = np.interp(FINE, f, like)
        cdf = np.cumsum(post) / post.sum()
        q = lambda p: float(FINE[np.argmax(cdf >= p)])
        pred = {k: float(np.mean(d['sims'][k])) for k in ('0', '35', '50', '100')}
        # probability of a slope at least as large (q<0.1) or at most as large (SC) as observed, for one third isotropic (35%)
        s35 = np.asarray(d['sims']['35'])
        tail = float(np.mean(s35 >= d['observed'])) if group == 'q_below_0.1' else float(np.mean(s35 <= d['observed']))
        out['mixture']['%s_beta%s' % (group, beta)] = {'median': q(0.5), 'lo68': q(0.16), 'hi68': q(0.84), 'lo95': q(0.05), 'up95': q(0.95),
                                                        'observed': d['observed'], 'mean_slope': pred, 'tail_f35': tail}
        r = out['mixture']['%s_beta%s' % (group, beta)]
        print('%-20s beta %s | isotropic fraction %.0f%% (68%% %.0f-%.0f), 95%% range %.0f-%.0f%% | slopes f=0 %.2f, 35%% %.2f, 100%% %.2f | tail at 35%% %.3f' % (
            group, beta, r['median'], r['lo68'], r['hi68'], r['lo95'], r['up95'], pred['0'], pred['35'], pred['100'], tail))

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
