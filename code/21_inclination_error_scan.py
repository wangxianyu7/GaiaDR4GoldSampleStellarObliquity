"""Amplitude slope for hosts with increasingly precise orbital inclinations (Section 4.2).

Hosts with large inclination uncertainties carry little information on sin i and dilute the slope, so a real trend should
steepen as they are removed.  Cuts at 30, 20, 15 and 10 deg; permutation within the orbit-significance bins and without them.
Writes outputs/inclination_error_scan.json.  Run from the top-level directory:  python code/21_inclination_error_scan.py"""
import numpy as np

from common import amplitude_hosts, groups, permutation_test, save_json, strata_of

N_PERM = 1_000_000
CUTS = (30.0, 20.0, 15.0, 10.0)
G = groups()
results = {}
for g, key in ((2, 'q_below_0.1'),):
    full = amplitude_hosts(G[key])
    results[key] = {'n_all': int(len(full)), 'error_quartiles': [float(v) for v in np.nanpercentile(full.inclination_error, [25, 50, 75])]}
    print('%-18s %d hosts, inclination-error quartiles %.1f / %.1f / %.1f deg' % (key, len(full), *results[key]['error_quartiles']))
    for c, cut in enumerate(CUTS):
        d = full[full.inclination_error.fillna(999.0) < cut].reset_index(drop=True)
        binned = permutation_test(d.log_sin_i.values, d.amp_resid.values, strata_of(d.significance.values), n_perm=N_PERM, seed=2100 + 10 * g + c)
        unbinned = permutation_test(d.log_sin_i.values, d.amp_resid.values, np.zeros(len(d), dtype=int), n_perm=N_PERM, seed=2150 + 10 * g + c)
        results[key]['%g' % cut] = {'N_amp': int(len(d)), 'n_below_45': int((d.inc_folded < 45).sum()), 'slope': binned['slope'], 'perm_sd': binned['perm_sd'],
                                    'sigma': binned['sigma'], 'sigma_unbinned': unbinned['sigma']}
        print('   error < %2g deg: %3d hosts (%2d with i < 45 deg) | slope %.2f +/- %.2f | %.2f sigma (significance bins), %.2f sigma (no bins)' % (
            cut, len(d), (d.inc_folded < 45).sum(), binned['slope'], binned['perm_sd'], binned['sigma'], unbinned['sigma']), flush=True)
save_json('inclination_error_scan.json', results)
print('written outputs/inclination_error_scan.json')
