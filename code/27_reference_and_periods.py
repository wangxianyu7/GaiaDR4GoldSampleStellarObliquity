"""Numbers of Sections 3.2 and 4.1, the Table 2 note, and Appendices A and B.

1. What makes the slope of the field-star reference of the giant planets: the reference (log amplitude minus residual) is
   regressed on Teff, log period and T magnitude among the hosts, and each coefficient is multiplied by the slope of that property
   on log10 sin i. Also the Spearman correlation of log sin i with log period.
2. Matching distance of the hosts brighter than T = 10: distance to the 64th reference star in the scaled units of
   code/03_build_sample.py, against the fainter hosts.
3. Hosts below q = 0.1 with TARS periods below 12 d (permutation test as in Table 1, 1e6 permutations).
Writes outputs/reference_and_periods.json.  Run from the top-level directory:  python code/27_reference_and_periods.py"""
import numpy as np
import pandas as pd
from scipy.spatial import cKDTree
from scipy.stats import spearmanr

from common import DATA, groups, amplitude_hosts, slope_test, save_json

UNITS = np.array([100.0, 0.05, 0.3])      # Teff (K), log P (dex), T mag, as in code/03_build_sample.py
G = groups()
results = {}

d = amplitude_hosts(G['giant_planets'])
x = d.log_sin_i.values
reference = d.log_amp.values - d.amp_resid.values
properties = {'teff': d.tars_teff.values, 'log_prot': d.log_prot.values, 'tmag': d.tars_Tmag.values}
design = np.column_stack([np.ones(len(d))] + list(properties.values()))
coefficients = np.linalg.lstsq(design, reference, rcond=None)[0][1:]
contribution = {}
for (name, values), coefficient in zip(properties.items(), coefficients):
    contribution[name] = float(coefficient * np.polyfit(x, values, 1)[0])
results['giant_planet_reference'] = {'contribution': contribution, 'teff_plus_tmag': contribution['teff'] + contribution['tmag'],
                                     'spearman_logsini_logprot': float(spearmanr(x, d.log_prot)[0])}
print('giant planets: reference-slope contributions', {k: round(v, 3) for k, v in contribution.items()},
      '| Teff + T %.3f | rho(log sin i, log P) %+.2f' % (contribution['teff'] + contribution['tmag'], results['giant_planet_reference']['spearman_logsini_logprot']))

field = pd.read_parquet(DATA / 'tars' / 'tars_field_rotators.parquet')
field = field[(field.ruwe < 1.25) & (~field.flag_multiple_periods.astype(bool))]
tree = cKDTree(np.column_stack([field.teff, np.log10(field.adopted_period), field.Tmag]) / UNITS)
hosts = pd.concat([amplitude_hosts(G[k]) for k in ('giant_planets', 'brown_dwarfs', 'stellar_companions')])
distance = tree.query(np.column_stack([hosts.tars_teff, hosts.log_prot, hosts.tars_Tmag]) / UNITS, k=64)[0][:, -1]
bright = hosts.tars_Tmag.values < 10
results['matching_distance'] = {'bright_median': float(np.median(distance[bright])), 'faint_median': float(np.median(distance[~bright])),
                                'n_bright': int(bright.sum())}
print('distance to the 64th reference star: T < 10 (%d hosts) %.2f, fainter %.2f' % (bright.sum(), np.median(distance[bright]), np.median(distance[~bright])))

q = amplitude_hosts(G['q_below_0.1'])
short = q[q.prot < 12].reset_index(drop=True)
r = slope_test(short, n_perm=1_000_000, seed=270)
r['N_amp'] = int(len(short))
results['q_below_0.1_period_below_12d'] = r
print('q < 0.1, P < 12 d: %d hosts, slope %.2f +/- %.2f, %.1f sigma' % (len(short), r['slope'], r['perm_sd'], r['sigma']))

save_json('reference_and_periods.json', results)
print('written outputs/reference_and_periods.json')
