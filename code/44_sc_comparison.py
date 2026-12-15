"""Comparison with Sagynbayeva & Casey (2026, arXiv:2612.22823): their statistic on their Gaia DR4 binaries, and its
dependence on the mass ratio among K dwarfs.

The detection-ratio method, the sample selection and every definition used here are those of S. Sagynbayeva &
A. R. Casey (2026), "Starspots reveal spin-orbit alignment in binaries", https://arxiv.org/abs/2612.22823 . This script
only reproduces their analysis; the method is theirs and differs from ours (Theil-Sen slope of TESS amplitude residuals
with a forward model).

Their method (Sections 2-3), reproduced exactly:
  * variable host: in the Gold sample of the Distefano et al. (2026) classification script (more than 2 valid segments, or
    exactly 2 with |best period - whole-series period| / best period > 0.2), rotation period 1-25 d, mean amplitude < 0.1 mag
  * peers: the other hosts in the same cell of equal-number bins in BP-RP, G, orbit parallax and orbit significance
    (6 bins each for the full sample)
  * detection ratio: number of variable hosts divided by the sum over hosts of the variable fraction of their peers, for
    face-on orbits (|cos i| >= 0.85) over edge-on orbits (|cos i| < 0.5); posterior Gamma(n + 1/2, rate = expected number)
  * relative amplitude: ln A of a variable host minus the mean ln A of its variable peers, quoted as 100 (e^x - 1) per cent
Their baseline: 0.863 (0.849-0.876) and -10.5%. Shuffling inclinations within cells: 1.003 +- 0.017.

Added here: the same detection ratio among K dwarfs (BP-RP 0.9-1.9) in two bins of mass ratio from nss_masses
(q = m2 / m1 below and above 0.5), also for the hosts most like ours (orbit parallax > 5 mas, period 300-3000 d), with peer
cells rebuilt within each subset (6 bins, or 4 for the small subset).

Needs data/gaia_sc/sc_hosts.parquet (code/43_fetch_sc_sample.py).
Run from the top-level directory:  python code/44_sc_comparison.py
Writes outputs/sc_comparison.json"""
import numpy as np
import pandas as pd

from common import DATA, save_json

FACE_ON = 0.85
EDGE_ON = 0.5
rng = np.random.default_rng(0)


def load_hosts():
    """Read the hosts of Sagynbayeva & Casey and flag their variable hosts."""
    hosts = pd.read_parquet(DATA / 'gaia_sc' / 'sc_hosts.parquet')
    hosts['source_id'] = hosts.source_id.astype('int64')
    relative_change = (hosts.best_rotation_period - hosts.pts).abs() / hosts.best_rotation_period
    gold_class = (hosts.num_valid_segments > 2) | ((hosts.num_valid_segments == 2) & (relative_change > 0.2))
    reliable = gold_class & hosts.best_rotation_period.between(1, 25) & (hosts.mean_fit_amplitude < 0.1)
    hosts['variable'] = reliable.astype(int)
    hosts['ln_amplitude'] = np.log(hosts.mean_fit_amplitude.where(hosts.variable == 1))
    hosts['abs_cos_i'] = np.abs(np.cos(np.deg2rad(hosts.inclination)))
    hosts['q'] = hosts.m2 / hosts.m1
    return hosts


def with_peers(hosts, n_bins):
    """Add the variable fraction and mean ln amplitude of each host's peers (same cell, host excluded).

    Parameters
    ----------
    hosts : pandas.DataFrame
        Output of load_hosts or a subset of it.
    n_bins : int
        Equal-number bins per cell dimension.

    Returns
    -------
    pandas.DataFrame
        Hosts with at least one peer, with columns peer_variable_fraction and relative_ln_amplitude.
    """
    hosts = hosts.copy()
    cell = np.zeros(len(hosts), dtype=int)
    for column in ('bp_rp', 'phot_g_mean_mag', 'plx_orb', 'significance'):
        cell = cell * n_bins + pd.qcut(hosts[column], n_bins, labels=False, duplicates='drop').values
    hosts['cell'] = cell
    grouped = hosts.groupby('cell')
    n_peers = grouped.variable.transform('size') - 1
    n_variable_peers = grouped.variable.transform('sum') - hosts.variable
    hosts['peer_variable_fraction'] = n_variable_peers / n_peers.replace(0, np.nan)
    sum_ln = grouped.ln_amplitude.transform('sum') - hosts.ln_amplitude.fillna(0)
    count_ln = grouped.ln_amplitude.transform('count') - hosts.variable
    hosts['relative_ln_amplitude'] = hosts.ln_amplitude - sum_ln / count_ln.replace(0, np.nan)
    return hosts[n_peers > 0].dropna(subset=['peer_variable_fraction'])


def detection_ratio_draws(hosts, n_draws=50000):
    """Posterior draws of the face-on over edge-on detection ratio."""
    face_on = hosts[hosts.abs_cos_i >= FACE_ON]
    edge_on = hosts[hosts.abs_cos_i < EDGE_ON]
    ratio_face = rng.gamma(face_on.variable.sum() + 0.5, 1.0 / face_on.peer_variable_fraction.sum(), n_draws)
    ratio_edge = rng.gamma(edge_on.variable.sum() + 0.5, 1.0 / edge_on.peer_variable_fraction.sum(), n_draws)
    return ratio_face / ratio_edge


def summary(hosts):
    """Detection ratio (median and 16-84%) and relative amplitude difference of face-on over edge-on hosts."""
    draws = detection_ratio_draws(hosts)
    face_on = hosts[hosts.abs_cos_i >= FACE_ON].relative_ln_amplitude.dropna()
    edge_on = hosts[hosts.abs_cos_i < EDGE_ON].relative_ln_amplitude.dropna()
    result = {'hosts': int(len(hosts)), 'variable': int(hosts.variable.sum()),
              'variable_face_on': int(hosts[hosts.abs_cos_i >= FACE_ON].variable.sum()),
              'detection_ratio': float(np.median(draws)),
              'detection_ratio_16_84': [float(np.percentile(draws, 16)), float(np.percentile(draws, 84))]}
    if len(face_on) > 2 and len(edge_on) > 2:
        difference = face_on.mean() - edge_on.mean()
        result['amplitude_difference_percent'] = float(100 * (np.exp(difference) - 1))
    return result, draws


def describe(label, result):
    amplitude = result.get('amplitude_difference_percent')
    amplitude_text = 'n/a' if amplitude is None else '%+.1f%%' % amplitude
    print('%-44s %7d hosts %6d variable | face-on/edge-on %.3f (%.3f-%.3f) | amplitude %s' % (
        label, result['hosts'], result['variable'], result['detection_ratio'], *result['detection_ratio_16_84'], amplitude_text))


hosts = load_hosts()
out = {'n_hosts': int(len(hosts)), 'n_variable': int(hosts.variable.sum())}
print('hosts %d (Sagynbayeva & Casey 928,433), variable %d (34,946)' % (out['n_hosts'], out['n_variable']))

full = with_peers(hosts, 6)
out['baseline'], _ = summary(full)
describe('baseline (theirs: 0.863, -10.5%)', out['baseline'])

shuffled_ratios = []
for repeat in range(20):
    shuffled = full.copy()
    shuffled['abs_cos_i'] = shuffled.groupby('cell').abs_cos_i.transform(lambda values: rng.permutation(values.values))
    shuffled_ratios.append(summary(shuffled)[0]['detection_ratio'])
out['shuffled_detection_ratio'] = [float(np.mean(shuffled_ratios)), float(np.std(shuffled_ratios))]
print('inclinations shuffled within cells: %.3f +- %.3f (theirs 1.003 +- 0.017)' % tuple(out['shuffled_detection_ratio']))

subsets = {'K dwarfs': (hosts[hosts.bp_rp.between(0.9, 1.9)], 6),
           'K dwarfs within 200 pc, P 300-3000 d': (hosts[hosts.bp_rp.between(0.9, 1.9) & (hosts.plx_orb > 5)
                                                          & hosts.period.between(300, 3000)], 4)}
for name, (subset, n_bins) in subsets.items():
    subset = with_peers(subset, n_bins)
    low_q = subset[subset.q < 0.5]
    high_q = subset[subset.q >= 0.5]
    low_result, low_draws = summary(low_q)
    high_result, high_draws = summary(high_q)
    out[name] = {'all': summary(subset)[0], 'q_below_0.5': low_result, 'q_above_0.5': high_result,
                 'probability_low_q_ratio_higher': float(np.mean(low_draws > high_draws))}
    print('\n' + name)
    describe('  all', out[name]['all'])
    describe('  q < 0.5', low_result)
    describe('  q >= 0.5', high_result)
    print('  P(detection ratio at q < 0.5 > at q >= 0.5) = %.3f' % out[name]['probability_low_q_ratio_higher'])

save_json('sc_comparison.json', out)
