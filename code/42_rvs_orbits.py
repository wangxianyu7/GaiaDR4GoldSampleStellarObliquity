"""Section 2.1: Gaia DR4 RVS two-body (SB1) orbits of the gold-sample hosts against their astrometric orbits.

Input: data/gaia_rvs/rvs_two_body_orbit_gold.parquet, the RvsTwoBodyOrbit rows of the 1800 gold hosts, read from the
ESA CDN bulk repository (Gaia/gdr4/Spectroscopy/RvsTwoBodyOrbit) with gaia_rv/fetch_rv_cdn.py.
For each host with an RVS orbit, the RV semi-amplitude of the primary predicted from the astrometric orbit
(period, eccentricity, inclination) and the dark-companion and host masses is compared with the RVS semi-amplitude.
Writes outputs/rvs_orbits.json.  Run from the top-level directory:  python code/42_rvs_orbits.py"""
import numpy as np
import pandas as pd

from common import DATA, MJ_PER_MSUN, Q_GP, Q_STARS, gold_all, save_json

G_SI, M_SUN, DAY = 6.674e-11, 1.989e30, 86400.0


def predicted_k(period_d, ecc, inc_deg, m2_mj, m1_msun):
    """RV semi-amplitude of the primary (km/s) implied by the astrometric orbit and masses.

    Parameters
    ----------
    period_d, ecc, inc_deg : array_like
        Astrometric period (d), eccentricity and inclination (deg).
    m2_mj, m1_msun : array_like
        Companion mass (MJ) and host mass (Msun).

    Returns
    -------
    numpy.ndarray
        K1 in km/s.
    """
    m2 = np.asarray(m2_mj) / MJ_PER_MSUN
    m1 = np.asarray(m1_msun)
    k = (2 * np.pi * G_SI / (np.asarray(period_d) * DAY)) ** (1 / 3) * m2 * M_SUN * np.abs(np.sin(np.deg2rad(inc_deg)))
    return k / ((m1 + m2) * M_SUN) ** (2 / 3) / np.sqrt(1 - np.asarray(ecc) ** 2) / 1e3


gold = gold_all()
rvs = pd.read_parquet(DATA / 'gaia_rvs' / 'rvs_two_body_orbit_gold.parquet')
m = gold.merge(rvs, on='source_id', suffixes=('_ast', '_rv'))
m['group'] = np.select([m.q < Q_GP, m.q < Q_STARS], ['giant_planets', 'brown_dwarfs'], 'stellar_companions')
m['k_pred'] = predicted_k(m.period_ast, m.eccentricity_ast, m.inclination_ast, m.m2_dark, m.m1_g_rp_eem)
m['period_match'] = np.abs(m.period_rv / m.period_ast - 1) < 0.1
m['k_ratio'] = m.semi_amplitude_primary / m.k_pred
ok = m[m.period_match]
out = {'n_with_rvs_orbit': int(len(m)), 'by_group': {k: int(v) for k, v in m.group.value_counts().items()},
       'n_period_within_10pc': int(m.period_match.sum()),
       'k_ratio_median': float(np.median(ok.k_ratio)), 'k_ratio_16_84': [float(v) for v in np.percentile(ok.k_ratio, [16, 84])],
       'k_ratio_median_by_group': {k: float(np.median(s.k_ratio)) for k, s in ok.groupby('group')}}
print('gold hosts with an RVS orbit: %d %s; periods within 10%%: %d' % (out['n_with_rvs_orbit'], out['by_group'], out['n_period_within_10pc']))
print('K_RVS / K_predicted: median %.2f (16-84%%: %.2f-%.2f); by group %s' % (out['k_ratio_median'], *out['k_ratio_16_84'], out['k_ratio_median_by_group']))
save_json('rvs_orbits.json', out)
print('written outputs/rvs_orbits.json')
