"""Numbers quoted in Sections 5.1 and 5.2: host and companion masses, eccentricities by orbit significance, and the hosts of
companions on nearly circular orbits. Run from the top-level directory:  python code/24_discussion_numbers.py   -> outputs/discussion_numbers.json"""
from common import MJ_PER_MSUN, amplitude_hosts, groups, permutation_test, save_json, strata_of

SOLAR_RADII_PER_AU = 215.03
G = groups()


results = {}
for key in ('giant_planets', 'brown_dwarfs', 'q_below_0.1'):
    d = G[key]
    semimajor_axis = ((d.m1_g_rp_eem + d.m2_dark / MJ_PER_MSUN) * (d.period / 365.25) ** 2) ** (1 / 3)
    stellar_radius = d.m1_g_rp_eem ** 0.8                       # main-sequence mass-radius relation, solar units
    in_stellar_radii = semimajor_axis * SOLAR_RADII_PER_AU / stellar_radius
    weak = d[d.significance < 10]
    strong = d[d.significance >= 20]
    results[key] = {'n': int(len(d)), 'median_a_over_rstar': float(in_stellar_radii.median()), 'median_host_mass': float(d.m1_g_rp_eem.median()),
                    'median_companion_mass': float(d.m2_dark.median()), 'fraction_above_5mj': float((d.m2_dark >= 5).mean()),
                    'median_e': float(d.eccentricity.median()), 'median_e_significance_below_10': float(weak.eccentricity.median()), 'n_below_10': int(len(weak)),
                    'median_e_significance_above_20': float(strong.eccentricity.median()), 'n_above_20': int(len(strong))}
    print('%-14s N %4d | a/R* %.0f | host mass %.2f | companion mass %.1f MJ, %.0f%% above 5 MJ | e median %.2f, %.2f at significance < 10 (N %d), %.2f at >= 20 (N %d)' % (
        key, len(d), results[key]['median_a_over_rstar'], results[key]['median_host_mass'], results[key]['median_companion_mass'], 100 * results[key]['fraction_above_5mj'],
        results[key]['median_e'], results[key]['median_e_significance_below_10'], len(weak), results[key]['median_e_significance_above_20'], len(strong)))
# --- hosts of companions on nearly circular orbits (Section 5.2)
hosts = amplitude_hosts(G['q_below_0.1'])
circular = hosts[hosts.eccentricity < 0.15].reset_index(drop=True)
test = permutation_test(circular.log_sin_i.values, circular.amp_resid.values, strata_of(circular.significance.values), n_perm=1_000_000, seed=2400)
results['nearly_circular'] = {'n': int(len(circular)), 'n_all': int(len(hosts)), 'slope': test['slope'], 'perm_sd': test['perm_sd'], 'sigma': test['sigma']}
print('q < 0.1, e < 0.15: %d of %d hosts | slope %.2f +/- %.2f (%.1f sigma)' % (len(circular), len(hosts), test['slope'], test['perm_sd'], test['sigma']))
save_json('discussion_numbers.json', results)
print('written outputs/discussion_numbers.json')
