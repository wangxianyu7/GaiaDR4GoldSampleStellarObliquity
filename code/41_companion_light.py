"""Appendix B.2 and Section 4.3: companion light and Rossby numbers of the hosts in the amplitude test.

1. TESS-band flux fraction of each stellar companion from a main-sequence mass-magnitude table, and the stellar-companion
   slope in the halves with less and more companion light.
2. Rossby number Ro = P_rot / tau_c of every host, with the convective turnover time tau_c(Teff) of Cranmer & Saar (2011).
Writes outputs/companion_light.json.  Run from the top-level directory:  python code/41_companion_light.py
(The injection test and the TARS-flag split of the exploratory version are not used in the Letter.)"""
import numpy as np

from common import MJ_PER_MSUN, amplitude_hosts, groups, permutation_test, save_json, strata_of

N_PERM = 1_000_000

# Main-sequence dwarfs (Pecaut & Mamajek 2013, 2022 table): mass (Msun), absolute G, absolute Ks. The TESS magnitude is
# approximated as G - 0.35 (G - Ks), which reproduces G - T of about 0.8 for K5 and 1.5 for M5 dwarfs.
MS_MASS = np.array([0.075, 0.08, 0.09, 0.10, 0.16, 0.23, 0.37, 0.44, 0.50, 0.57, 0.63, 0.70, 0.78, 0.88])
MS_G = np.array([17.5, 16.8, 15.9, 14.6, 12.9, 11.6, 10.1, 9.3, 8.7, 8.2, 7.6, 6.9, 6.4, 5.8])
MS_KS = np.array([10.6, 10.3, 9.9, 9.4, 8.5, 7.6, 6.5, 6.0, 5.6, 5.2, 4.95, 4.6, 4.3, 3.9])


def tess_abs_mag(mass_msun):
    """Approximate absolute TESS magnitude of a main-sequence dwarf.

    Parameters
    ----------
    mass_msun : array_like
        Stellar mass (Msun), interpolated within 0.075-0.88 Msun.

    Returns
    -------
    numpy.ndarray
        Absolute TESS magnitude.
    """
    g = np.interp(mass_msun, MS_MASS, MS_G)
    ks = np.interp(mass_msun, MS_MASS, MS_KS)
    return g - 0.35 * (g - ks)


def companion_flux_fraction(h):
    """Fraction of the TESS flux contributed by the companion (zero below 0.075 Msun).

    Parameters
    ----------
    h : pandas.DataFrame
        Hosts with companion mass m2_dark (MJ) and host mass m1_g_rp_eem (Msun).

    Returns
    -------
    numpy.ndarray
        Companion flux / total flux.
    """
    m2 = h.m2_dark.values / MJ_PER_MSUN
    dt = tess_abs_mag(np.clip(m2, 0.075, None)) - tess_abs_mag(h.m1_g_rp_eem.values)
    ratio = np.where(m2 >= 0.075, 10 ** (-0.4 * dt), 0.0)
    return ratio / (1 + ratio)


def tau_c(teff):
    """Convective turnover time (d) of Cranmer & Saar (2011, Eq. 36).

    Parameters
    ----------
    teff : array_like
        Effective temperature (K).

    Returns
    -------
    numpy.ndarray
        Turnover time in days.
    """
    teff = np.asarray(teff, dtype=float)
    return 314.24 * np.exp(-(teff / 1952.5) - (teff / 6250.0) ** 18) + 0.002


def slope_test(h, seed):
    """Stratified permutation test of the amplitude slope (as in Section 3.2).

    Parameters
    ----------
    h : pandas.DataFrame
        Hosts of the amplitude test.
    seed : int
        Seed of the permutations.

    Returns
    -------
    dict
        n, slope, perm_sd and sigma.
    """
    t = permutation_test(h.log_sin_i.values, h.amp_resid.values, strata_of(h.significance.values), n_perm=N_PERM, seed=seed)
    return {'n': int(len(h)), 'slope': t['slope'], 'perm_sd': t['perm_sd'], 'sigma': t['sigma']}


H = {k: amplitude_hosts(groups()[k]).reset_index(drop=True) for k in ('giant_planets', 'brown_dwarfs', 'stellar_companions')}
sc = H['stellar_companions'].copy()
sc['f_comp'] = companion_flux_fraction(sc)
cut = float(np.median(sc.f_comp))
out = {'companion_flux_fraction_percentiles_5_50_95': [float(v) for v in np.percentile(sc.f_comp, [5, 50, 95])],
       'less_light': slope_test(sc[sc.f_comp <= cut], 411), 'more_light': slope_test(sc[sc.f_comp > cut], 412),
       'rossby_median': {k: float(np.median(h.prot / tau_c(h.tars_teff))) for k, h in H.items()}}
print('companion TESS flux fraction 5/50/95%%: %.4f / %.4f / %.4f' % tuple(out['companion_flux_fraction_percentiles_5_50_95']))
for k in ('less_light', 'more_light'):
    r = out[k]
    print('%-10s N %2d  slope %+.2f +- %.2f (%.1f sigma)' % (k, r['n'], r['slope'], r['perm_sd'], r['sigma']))
print('median Rossby number:', ', '.join('%s %.2f' % kv for kv in out['rossby_median'].items()))
save_json('companion_light.json', out)
print('written outputs/companion_light.json')
