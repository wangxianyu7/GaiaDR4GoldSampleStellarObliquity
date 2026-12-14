"""Section 4.1: does the detection of rotation depend on the orbital inclination? Among all searched hosts (after the quality rules), compare
the mean log10 sin i of the hosts with and without detected rotation; significance by shuffling the inclinations within bins of
orbit significance (as in the paper), also within bins of T mag. Stellar companions serve as a control.
Run from the top-level directory:  python code/30_detection_vs_inclination.py   -> outputs/detection_vs_inclination.json"""

import numpy as np
from scipy.stats import norm

from common import groups, kept_if_detected, strata_of, PROT_MIN, save_json

G = groups()
rng = np.random.default_rng(0)
results = {}
for name in ('giant_planets', 'brown_dwarfs', 'q_below_0.1', 'stellar_companions'):
    h = G[name]
    # hosts of the selection fit: quality rules as if detected, and detected periods below 1 d left out
    h = h[kept_if_detected(h) & ~((h.rot_detected == 1) & (h.prot < PROT_MIN))].reset_index(drop=True)
    detected = (h.rot_detected == 1).values
    x = h.log_sin_i.values
    for label, strata in (('orbit significance', strata_of(h.significance.values)), ('T mag', strata_of(h.t4_Tmag.values))):
        blocks = [np.where(strata == s)[0] for s in np.unique(strata)]
        observed = x[detected].mean() - x[~detected].mean()
        null = np.empty(1_000_000)
        for k in range(len(null)):
            xp = x.copy()
            for b in blocks:
                xp[b] = x[rng.permutation(b)]
            null[k] = xp[detected].mean() - xp[~detected].mean()
        p = (np.sum(null >= observed) + 1) / (len(null) + 1)
        edge = np.degrees(np.arcsin(10 ** x)) >= 60
        results['%s_%s' % (name, label.replace(' ', '_'))] = {'n': int(len(h)), 'n_detected': int(detected.sum()), 'fraction_edge_on': float(detected[edge].mean()),
                                                               'fraction_face_on': float(detected[~edge].mean()), 'p': float(p), 'sigma': float(norm.isf(p))}
        print('%-18s N %3d, detected %3d | fraction detected: i>=60 %.2f, i<60 %.2f | mean log sin i det-undet %+.3f | within %-18s p = %.4f (%.1f sigma)' % (
            name, len(h), detected.sum(), detected[edge].mean(), detected[~edge].mean(), observed, label, p, norm.isf(p)))
save_json('detection_vs_inclination.json', results)
