"""Amplitude slopes and permutation significances quoted in the Letter.

Table 1 (upper block): the four samples, 1e6 permutations (Section 3.2).
Table 1 (lower block, Section 4.4): split at e = 0.4, 1e6 permutations.
Writes outputs/slopes.json.  Run from the top-level directory:  python code/10_slopes.py"""
from common import groups, amplitude_hosts, slope_test, save_json

N_MAIN = 1_000_000
N_ECC = 1_000_000
results = {}
G = groups()

print('== Table 1, upper block (%d permutations)' % N_MAIN)
for k, (name, g) in enumerate(G.items()):
    d = amplitude_hosts(g)
    r = slope_test(d, n_perm=N_MAIN, seed=10 + k)
    r.update(N=len(g), N_amp=len(d))
    results['main_' + name] = r
    print('%-20s N %4d N_amp %3d | slope %.2f +/- %.2f | k %d of %d, p %.2e (%.2f%%) | %.1f sigma' % (
        name, len(g), len(d), r['slope'], r['perm_sd'], r['k'], r['B'], r['p'], 100 * r['p'], r['sigma']), flush=True)

print('\n== Table 1, lower block: split at e = 0.4 (%d permutations)' % N_ECC)
for k, (name, g) in enumerate(G.items()):
    if name == 'stellar_companions':
        continue      # Table 1 gives the split for the giant planets and brown dwarfs only
    for side, keep in (('e_lt_0.4', g.eccentricity < 0.4), ('e_ge_0.4', g.eccentricity >= 0.4)):
        sub = g[keep]
        d = amplitude_hosts(sub)
        r = slope_test(d, n_perm=N_ECC, seed=40 + k)
        r.update(N=len(sub), N_amp=len(d))
        results['ecc_%s_%s' % (name, side)] = r
        print('%-20s %-9s N %4d N_amp %3d | slope %.2f +/- %.2f | k %d of %d | %.2f sigma' % (name, side, len(sub), len(d), r['slope'], r['perm_sd'], r['k'], r['B'], r['sigma']), flush=True)

save_json('slopes.json', results)
print('\nwritten outputs/slopes.json')
