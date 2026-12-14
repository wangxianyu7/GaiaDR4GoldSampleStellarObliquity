"""Section 4.3: tests of the contrast between the slopes below and above q = 0.1 beyond the plain group-label permutation.
(1) bootstrap of hosts within each group (1e5 resamples): fraction of resamples with a positive difference;
(2) group-label permutation within cells of Teff, T magnitude and log P tertiles (27 cells), 1e6 permutations;
(3) group-label permutation within bins of orbit significance, 1e6 permutations;
(4) the unstratified group-label permutation of Section 4.3, 1e6 permutations (code/19_adjustment_check.py repeats it).
Writes outputs/contrast_validation.json.  Run from the top-level directory:  python code/36_contrast_validation.py"""
from multiprocessing import get_context

import numpy as np
import pandas as pd
from scipy.stats import norm

from common import N_CPU, amplitude_hosts, groups, save_json, strata_of, theil_sen

N_BOOT = 100_000
N_PERM = 1_000_000
G = groups()
q, s = amplitude_hosts(G['q_below_0.1']), amplitude_hosts(G['stellar_companions'])
obs = theil_sen(q.log_sin_i, q.amp_resid) - theil_sen(s.log_sin_i, s.amp_resid)
pool_df = pd.concat([q.assign(g=1), s.assign(g=0)], ignore_index=True)
X, Y, LAB = pool_df.log_sin_i.values, pool_df.amp_resid.values, pool_df.g.values.astype(bool)
QX, QY, SX, SY = q.log_sin_i.values, q.amp_resid.values, s.log_sin_i.values, s.amp_resid.values


def _boot(args):
    """Worker: slope contrast q<0.1 minus SC for bootstrap resamples of hosts within each group.

    Parameters
    ----------
    args : tuple
        (n, seed): number of resamples and random seed.

    Returns
    -------
    ndarray, shape (n,)
        Theil-Sen slope differences, in dex per dex of sin i.
    """
    n, seed = args
    rng = np.random.default_rng(seed)
    out = np.empty(n)
    for b in range(n):
        i = rng.integers(0, len(QX), len(QX))
        j = rng.integers(0, len(SX), len(SX))
        out[b] = theil_sen(QX[i], QY[i]) - theil_sen(SX[j], SY[j])
    return out


def _perm(args):
    """Worker: slope contrast under group-label permutation of the pooled hosts within cells.

    Parameters
    ----------
    args : tuple
        (n, seed, strata): number of permutations, random seed, and integer cell labels of shape (len(X),).

    Returns
    -------
    ndarray, shape (n,)
        Theil-Sen slope of the relabelled q<0.1 group minus that of the relabelled SC group.
    """
    n, seed, strata = args
    rng = np.random.default_rng(seed)
    cells = [np.where(strata == c)[0] for c in np.unique(strata)]
    out = np.empty(n)
    for b in range(n):
        lab = LAB.copy()
        for c in cells:
            lab[c] = rng.permutation(lab[c])
        out[b] = theil_sen(X[lab], Y[lab]) - theil_sen(X[~lab], Y[~lab])
    return out


def run(fn, total, *extra, seed=0):
    """Split total draws of a worker over N_CPU processes and concatenate the results.

    Parameters
    ----------
    fn : callable
        _boot or _perm.
    total : int
        Requested number of draws (each worker does total // N_CPU + 1).
    *extra
        Further worker arguments, e.g. the strata array for _perm.
    seed : int
        Base seed. Worker c uses seed * 1000 + c.

    Returns
    -------
    ndarray
        All draws, slightly more than total.
    """
    with get_context('fork').Pool(N_CPU) as pool:
        return np.concatenate(pool.map(fn, [(total // N_CPU + 1, seed * 1000 + c) + extra for c in range(N_CPU)]))


boot = run(_boot, N_BOOT, seed=1)
results = {'observed_difference': float(obs), 'bootstrap': {'sd': float(boot.std()), 'fraction_positive': float(np.mean(boot > 0)), 'n': int(len(boot))}}
print('observed difference %.3f | bootstrap sd %.3f, positive in %.4f of %d resamples' % (obs, boot.std(), np.mean(boot > 0), len(boot)))
cov = sum(pd.qcut(pool_df[c], 3, labels=False).values * 3 ** k for k, c in enumerate(['tars_teff', 'tars_Tmag', 'log_prot']))
for k, (name, st) in enumerate((('covariate_cells', cov), ('significance_bins', strata_of(pool_df.significance.values)), ('unstratified', np.zeros(len(pool_df), int)))):
    null = run(_perm, N_PERM, st, seed=10 + k)
    p = (np.sum(null >= obs) + 1) / (len(null) + 1)
    results[name] = {'null_mean': float(null.mean()), 'null_sd': float(null.std()), 'p_one_sided': float(p), 'sigma': float(norm.isf(p)), 'n': int(len(null))}
    print('%-18s null mean %+.3f sd %.3f | one-sided p %.5f (%.2f sigma)' % (name, null.mean(), null.std(), p, norm.isf(p)), flush=True)
save_json('contrast_validation.json', results)
print('written outputs/contrast_validation.json')
