"""Quick checks of the core statistics (seconds). Run from the top-level directory:  python code/00_selfcheck.py
Fails with an AssertionError if the slope estimator disagrees with scipy, if invalid input is not refused, or if the
permutation test returns a finite significance for data on which the slope is undefined."""
import numpy as np
from scipy.stats import theilslopes

from common import permutation_test, strata_of, theil_sen

rng = np.random.default_rng(1)
x = rng.normal(size=60)
y = 0.7 * x + rng.normal(scale=0.3, size=60)

# the slope agrees with scipy's Theil-Sen estimator
assert abs(theil_sen(x, y) - theilslopes(y, x)[0]) < 1e-12

# invalid input is refused rather than turned into a number
for bad_x, bad_y, why in ((np.ones(20), rng.normal(size=20), 'constant x'),
                          (rng.normal(size=20), np.full(20, np.nan), 'NaN in y'),
                          (rng.normal(size=20), rng.normal(size=19), 'different lengths')):
    for function in (lambda: theil_sen(bad_x, bad_y), lambda: permutation_test(bad_x, bad_y, np.zeros(len(bad_x)), n_perm=50)):
        try:
            function()
        except ValueError:
            pass
        else:
            raise AssertionError('accepted invalid input: ' + why)

# fewer hosts than one bin needs: a single stratum, not an error
assert set(strata_of(np.arange(7.0))) == {0}

# a strong trend is significant, no trend is not, and p follows (k+1)/(B+1)
r = permutation_test(x, y, strata_of(rng.uniform(size=60)), n_perm=2000, seed=3)
assert r['p'] == (r['k'] + 1) / (r['B'] + 1) and r['B'] == 2000 and r['sigma'] > 3
r0 = permutation_test(x, rng.normal(size=60), strata_of(rng.uniform(size=60)), n_perm=2000, seed=3)
assert r0['sigma'] < 3
print('self-check passed')
