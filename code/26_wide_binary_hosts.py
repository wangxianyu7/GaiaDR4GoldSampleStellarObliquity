"""Hosts in resolved wide binaries (Section 2.1) and the amplitude slopes when they are kept (Section 4.1).
Writes outputs/wide_binaries.json. Run from the top-level directory:  python code/26_wide_binary_hosts.py"""
import numpy as np
import pandas as pd

from common import DATA, amplitude_hosts, gold_searched_all, groups, save_json, slope_test

N_PERMUTATIONS = 1_000_000
flags_all = pd.read_csv(DATA / 'wide_binaries' / 'gold_wide_binaries.csv', dtype={'source_id': 'int64'})   # all 1800 gold hosts
everything = gold_searched_all()
# the TARS-searched hosts only (1753); the 5 wide binaries among the 47 unsearched gold hosts enter only Appendix E
flags = flags_all[flags_all.source_id.isin(everything.source_id.astype('int64'))]
wide = flags[flags.wide_binary]
ids = set(wide.source_id)
out = {'searched_all': int(len(everything)), 'wide_binaries': int(len(ids)), 'searched_kept': int((~everything.source_id.astype('int64').isin(ids)).sum()),
       'wide_binaries_all_gold': int(flags_all.wide_binary.sum()),
       'fraction_percent': float(100 * len(ids) / len(everything)), 'in_catalog': int(flags.in_catalog.sum()),
       'separation_au_16_50_84': [float(v) for v in np.percentile(wide.separation_au, [16, 50, 84])],
       'separation_au_min_max': [float(wide.separation_au.min()), float(wide.separation_au.max())], 'groups': {}}
print('searched hosts %d, in wide binaries %d (%.1f%%), kept %d' % (out['searched_all'], out['wide_binaries'], out['fraction_percent'], out['searched_kept']))
print('separations (au): 16%% %.0f, median %.0f, 84%% %.0f' % tuple(out['separation_au_16_50_84']))

with_all = groups(include_wide_binaries=True)
without = groups()
for seed, key in enumerate(('giant_planets', 'brown_dwarfs', 'q_below_0.1', 'stellar_companions')):
    a = amplitude_hosts(with_all[key])
    removed = a[a.source_id.astype('int64').isin(ids)].reset_index(drop=True)
    row = {'searched_all': int(len(with_all[key])), 'searched_kept': int(len(without[key])), 'searched_wide': int(len(with_all[key]) - len(without[key])),
           'amplitude_all': int(len(a)), 'amplitude_kept': int(len(amplitude_hosts(without[key]))), 'amplitude_wide': int(len(removed))}
    row['slope_with_wide_binaries'] = slope_test(a, n_perm=N_PERMUTATIONS, seed=40 + seed)
    if len(removed) >= 20:
        row['slope_wide_binaries_only'] = slope_test(removed, n_perm=N_PERMUTATIONS, seed=50 + seed)
    out['groups'][key] = row
    r = row['slope_with_wide_binaries']
    text = '%-20s searched %4d, wide %3d | amplitude test %3d, wide %2d | slope with wide-binary hosts kept %.2f +/- %.2f (%.1f sigma)' % (
        key, row['searched_all'], row['searched_wide'], row['amplitude_all'], row['amplitude_wide'], r['slope'], r['perm_sd'], r['sigma'])
    if 'slope_wide_binaries_only' in row:
        w = row['slope_wide_binaries_only']
        text += ' | wide-binary hosts only %.2f +/- %.2f (N=%d)' % (w['slope'], w['perm_sd'], len(removed))
    print(text)
save_json('wide_binaries.json', out)
