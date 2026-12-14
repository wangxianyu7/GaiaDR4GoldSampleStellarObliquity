"""Numbers quoted in the text that are not in Table 1.

Section 2.2: sample counts.  Section 5.2: comparison with the Biddle & Zhang relation.  Section 5.1: edge-on excess.
Needs outputs/sims/ (12_simulate_slopes.py).  Writes outputs/text_numbers.json.  Run from the top-level directory:  python code/14_text_numbers.py"""
import json
from pathlib import Path

import numpy as np

from common import OUT, groups, gold_searched, gold_searched_all, amplitude_hosts, load_sample, save_json

R = {}
sample = load_sample()
gold = sample[sample.gold & (sample.m2_dark < 120)]
searched = gold_searched(sample)
G = groups(sample)
R['gold_total'] = int(len(gold))
searched_all = gold_searched_all(sample)
R['gold_searched'] = int(len(searched_all))            # searched by TARS, before the hosts in wide binaries are removed
R['gold_searched_kept'] = int(len(searched))           # the sample of the Letter
print('gold %d, searched %d, kept %d' % (R['gold_total'], R['gold_searched'], R['gold_searched_kept']))

# --- eccentricity split against the relation of Biddle & Zhang (2026), not in the Letter any more, kept for reference
# Their relation is for the rms of Delta i = |i_star - i_orb| (radians), a lower limit to the obliquity.  For a Fisher
# distribution this rms is close to sigma = kappa^-1/2 at small sigma and falls below it at larger sigma, so it is
# converted to the equivalent Fisher sigma by simulation with the orbital inclinations of the q < 0.1 hosts.
below = amplitude_hosts(G['q_below_0.1'])
sims = json.loads(Path(OUT / 'sims' / 'slopes_q_below_0.1_beta1.00.json').read_text())['sims']
grid = np.array(sorted(float(k) for k in sims if k != 'iso'))
mean_slope = np.array([np.mean(sims['%g' % g]) for g in grid])


def rms_inclination_difference(sigma_deg, inclinations_deg, n_rep=2000, seed=0):
    """Rms of |i_star - i_orb| for spins drawn from a Fisher distribution about the orbit normal.

    Used to convert the Biddle & Zhang (2026) rms relation into an equivalent Fisher dispersion (Section 5.2).

    Parameters
    ----------
    sigma_deg : float
        Fisher dispersion sigma = kappa^-1/2 of the obliquity, in deg.
    inclinations_deg : ndarray, shape (n,)
        Folded orbital inclinations of the hosts, in deg (0-90).
    n_rep : int
        Number of spin draws per host.
    seed : int
        Seed of the random generator.

    Returns
    -------
    float
        Rms of i_star - i_orb in deg, with i_star folded to 0-90 deg.
    """
    rng = np.random.default_rng(seed)
    i_orb = np.tile(np.deg2rad(inclinations_deg), n_rep)
    kappa = 1.0 / np.deg2rad(sigma_deg) ** 2
    u = rng.random(len(i_orb))
    psi = np.arccos(np.clip(1 + np.log(u + (1 - u) * np.exp(-2 * kappa)) / kappa, -1, 1))
    phi = rng.uniform(0, 2 * np.pi, len(i_orb))
    cos_istar = np.cos(psi) * np.cos(i_orb) + np.sin(psi) * np.sin(i_orb) * np.cos(phi)
    i_star = np.arccos(np.abs(np.clip(cos_istar, -1, 1)))      # folded to 0-90 deg, as v sin i gives sin i_star
    return float(np.degrees(np.sqrt(np.mean((i_star - i_orb) ** 2))))


SIGMA_GRID = np.arange(2.0, 46.0, 1.0)
RMS_GRID = np.array([rms_inclination_difference(sg, below.inc_folded.values) for sg in SIGMA_GRID])


def fisher_sigma(rms_deg):
    """Fisher dispersion that gives this rms inclination difference, interpolated on RMS_GRID.

    Parameters
    ----------
    rms_deg : float
        Rms of |i_star - i_orb| in deg.

    Returns
    -------
    float
        Equivalent Fisher sigma in deg (clipped to the 2-45 deg grid).
    """
    return float(np.interp(rms_deg, RMS_GRID, SIGMA_GRID))


ecc = {'rms_over_sigma_at_10_20': [float(np.interp(10, SIGMA_GRID, RMS_GRID) / 10), float(np.interp(20, SIGMA_GRID, RMS_GRID) / 20)]}
for half, sel in (('low', below.eccentricity < 0.4), ('high', below.eccentricity >= 0.4)):
    e_med = float(below[sel].eccentricity.median())
    rms = float(np.degrees(0.63 * e_med))
    sigma = fisher_sigma(rms)
    ecc[half] = {'median_e': e_med, 'rms_biddle': rms, 'sigma_fisher': sigma, 'expected_slope': float(np.interp(sigma, grid, mean_slope))}
ecc['sample'] = {'rms_e0.4': float(np.degrees(0.63 * 0.4)), 'rms_e0.5': float(np.degrees(0.63 * 0.5)),
                 'sigma_e0.4': fisher_sigma(np.degrees(0.63 * 0.4)), 'sigma_e0.5': fisher_sigma(np.degrees(0.63 * 0.5))}
R['ecc_split_biddle'] = ecc
print('eccentricity split, q < 0.1: median e %.2f / %.2f, Biddle rms %.1f / %.1f deg, Fisher sigma %.1f / %.1f deg, expected slopes %.2f / %.2f | '
      'e = 0.4-0.5: rms %.1f-%.1f, sigma %.1f-%.1f | rms/sigma at 10, 20 deg: %.2f, %.2f' % (
          ecc['low']['median_e'], ecc['high']['median_e'], ecc['low']['rms_biddle'], ecc['high']['rms_biddle'], ecc['low']['sigma_fisher'], ecc['high']['sigma_fisher'],
          ecc['low']['expected_slope'], ecc['high']['expected_slope'], ecc['sample']['rms_e0.4'], ecc['sample']['rms_e0.5'], ecc['sample']['sigma_e0.4'], ecc['sample']['sigma_e0.5'],
          *ecc['rms_over_sigma_at_10_20']))

# --- excess amplitude of the most edge-on hosts (Discussion, first paragraph)
edge = amplitude_hosts(G['giant_planets'])
edge = edge[edge.inc_folded >= 70]
R['edge_on_excess_giant_planets'] = {'n': int(len(edge)), 'mean': float(edge.amp_resid.mean()), 'median': float(edge.amp_resid.median())}
print('giant-planet hosts with i >= 70 deg: %d, amplitude residual mean %.3f, median %.3f dex' % (len(edge), edge.amp_resid.mean(), edge.amp_resid.median()))

save_json('text_numbers.json', R)
print('written outputs/text_numbers.json')
