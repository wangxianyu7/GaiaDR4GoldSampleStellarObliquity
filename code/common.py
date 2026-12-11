"""Shared definitions for every script of the release. Run all scripts from the top-level directory (the one that holds code/ and data/).

Sample (Section 2): Gaia DR4 gold sample below 120 MJ, hosts searched by TARS and not in a resolved wide binary,
split at q = 0.0276 and q = 0.1.
Amplitude test (Section 3): hosts with a TARS period of at least 1 d and an amplitude residual, after the two quality rules
(rule 1: TARS period < 5 d with a TARS contaminating source; rule 2: TESS contamination ratio > 1).
Statistic: Theil-Sen slope of the amplitude residual on log10 sin i. Significance: one-sided permutation p-value, with the
orbital inclinations shuffled within 12 bins of orbit significance, quoted as the equivalent Gaussian sigma."""
from pathlib import Path
import multiprocessing as mp
import os

import numpy as np
import pandas as pd
from scipy.stats import norm

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / 'data'
OUT = ROOT / 'outputs'
OUT.mkdir(exist_ok=True)

MJ_PER_MSUN = 1047.57
GOLD_MASS_MAX = 120.0          # MJ
Q_GP = 0.0276                  # giant planets below, brown dwarfs above
Q_STARS = 0.10                 # brown dwarfs below, stellar companions above
PROT_MIN = 1.0                 # d, shortest TARS period in the amplitude test
RULE1_PERIOD = 5.0             # d
RULE2_CONTAM = 1.0             # TESS contamination ratio
N_STRATA = 12                  # orbit-significance bins of the permutation test
N_CPU = int(os.environ.get('N_CPU', min(9, os.cpu_count() or 1)))   # worker processes; set N_CPU to override

GROUP_NAMES = {'giant_planets': 'Giant planets', 'brown_dwarfs': 'Brown dwarfs', 'q_below_0.1': 'Giant planets and brown dwarfs',
               'stellar_companions': 'Stellar companions'}


def load_sample():
    sample = pd.read_csv(DATA / 'sample.csv')
    sample['q'] = sample.m2_dark / MJ_PER_MSUN / sample.m1_g_rp_eem
    sample['source_id'] = sample.source_id.astype('int64')
    return sample


def gold_all(sample=None):
    """All gold-sample hosts below 120 MJ, whether or not TARS searched them, including resolved wide binaries (1800 hosts)."""
    s = load_sample() if sample is None else sample
    return s[s.gold & (s.m2_dark < GOLD_MASS_MAX)].copy()


def gold_searched_all(sample=None):
    """Gold-sample hosts below 120 MJ that TARS searched, including members of resolved wide binaries (1753 hosts)."""
    s = load_sample() if sample is None else sample
    return s[s.searched & s.gold & (s.m2_dark < GOLD_MASS_MAX)].copy()


def wide_binary_ids():
    """Hosts that are members of a resolved wide binary (El-Badry, Rix & Heintz 2021, chance-alignment probability below 0.1)."""
    table = pd.read_csv(DATA / 'wide_binaries' / 'gold_wide_binaries.csv', dtype={'source_id': 'int64'})
    return set(table.loc[table.wide_binary, 'source_id'])


def gold_searched(sample=None):
    """The sample of the Letter: searched gold-sample hosts below 120 MJ that are not members of a resolved wide binary."""
    g = gold_searched_all(sample)
    return g[~g.source_id.astype('int64').isin(wide_binary_ids())].copy()


def groups(sample=None, include_wide_binaries=False):
    g = gold_searched_all(sample) if include_wide_binaries else gold_searched(sample)
    return {
        'giant_planets': g[g.q < Q_GP],
        'brown_dwarfs': g[(g.q >= Q_GP) & (g.q < Q_STARS)],
        'q_below_0.1': g[g.q < Q_STARS],
        'stellar_companions': g[g.q >= Q_STARS],
    }


def quality_bad(h):
    """True for detected hosts removed by the two quality rules."""
    rule1 = (h.prot < RULE1_PERIOD) & (h.final_n_contams.fillna(0) > 0)
    rule2 = h.tess_contamratio.fillna(0) > RULE2_CONTAM
    return (h.rot_detected == 1) & (rule1 | rule2)


def selection_covariates(h):
    """Covariates z of the selection model: intercept, TESS magnitude and effective temperature. The sector count and the
    orbit significance were tested as further covariates and dropped: they changed the dispersions by < 1 deg."""
    return np.column_stack([np.ones(len(h)), h.t4_Tmag.values - 12.0, (h.t4_teff.values - 4700.0) / 500.0])


def selection_medians(group, beta):
    """Posterior medians of the selection parameters of a group, fitted at this beta (code/selection_model/fit_selection.py)."""
    import json
    path = DATA / 'selection' / 'draws' / ('nuisance_%s_beta%.2f.json' % (group, beta))
    return json.loads(Path(path).read_text())['median']


# ---- rotation period in the selection model (Section 3.3) ----
LOG_P_CENTRE = 1.1             # log10 P (d) about which the period dependence of the amplitude is centred
N_TWINS = 200                  # field rotators nearest in Teff and T mag that supply the period distribution of a host
ISO_LOG_SIN = np.log10(np.sqrt(1 - ((np.arange(16) + 0.5) / 16) ** 2))     # isotropic inclinations, cos i uniform
_TWIN_FIELD = {}


def twin_log_periods(h, k=N_TWINS):
    """log10 periods of the k TARS field rotators nearest to each host in (Teff / 100 K, T / 0.3 mag), from the pool of the
    amplitude references (single period, RUWE < 1.25) with periods of PROT_MIN to 40 d. Shape (hosts, k).
    These are periods of detected field rotators; the selection model reweights them by the inverse probability of detection
    (period_weights) to obtain the period distribution of active hosts."""
    from scipy.spatial import cKDTree
    if not _TWIN_FIELD:
        field = pd.read_parquet(DATA / 'tars' / 'tars_field_rotators.parquet')
        field = field[(field.ruwe < 1.25) & (~field.flag_multiple_periods.astype(bool)) & field.adopted_period.between(PROT_MIN, 40)]
        _TWIN_FIELD['tree'] = cKDTree(np.column_stack([field.teff.values / 100.0, field.Tmag.values / 0.3]))
        _TWIN_FIELD['log_p'] = np.log10(field.adopted_period.values)
    _, index = _TWIN_FIELD['tree'].query(np.column_stack([h.t4_teff.values / 100.0, h.t4_Tmag.values / 0.3]), k=k)
    return _TWIN_FIELD['log_p'][index]


def period_weights(mean0, c_p, s, beta, level, log_p):
    """Weights of the period nodes log_p (hosts, nodes) that turn the detected-field period distribution into that of active
    hosts: the inverse probability that a star with this period and isotropic orientation is detected, normalised per host."""
    from scipy.special import ndtr
    mean = mean0[:, None, None] + c_p * (log_p[:, :, None] - LOG_P_CENTRE) + beta * ISO_LOG_SIN[None, None, :]
    p_detect = ndtr((mean - level[:, None, None]) / s).mean(axis=2)
    w = 1.0 / np.clip(p_detect, 1e-6, None)
    return w / w.sum(axis=1, keepdims=True)


def kept_if_detected(h):
    """True for hosts that the quality rules would keep if their rotation were detected. Used by the simulations, which may
    'detect' hosts that are undetected in the data. Rule 2 (contamination ratio) applies to every host; rule 1 needs the
    detected period, which the simulations do not model, so it is applied only to the hosts detected in the data."""
    return ~quality_bad(h) & ~(h.tess_contamratio.fillna(0) > RULE2_CONTAM)


def amplitude_hosts(h):
    """Hosts in the amplitude test."""
    d = h[(h.rot_detected == 1) & (h.prot >= PROT_MIN) & h.amp_resid.notna()]
    return d[~quality_bad(d)].reset_index(drop=True)


def check_xy(x, y):
    """Raise for input on which the slope or its significance is undefined, instead of returning NaN or a spurious p-value."""
    if len(x) != len(y):
        raise ValueError('x and y differ in length (%d, %d)' % (len(x), len(y)))
    if not (np.all(np.isfinite(x)) and np.all(np.isfinite(y))):
        raise ValueError('x or y contains NaN or infinite values')
    if len(np.unique(x)) < 2:
        raise ValueError('fewer than two distinct x values: the slope is undefined')


def theil_sen(x, y):
    x = np.asarray(x, float)
    y = np.asarray(y, float)
    check_xy(x, y)
    first, second = np.triu_indices(len(x), 1)
    dx = x[second] - x[first]
    ok = dx != 0
    return float(np.median((y[second] - y[first])[ok] / dx[ok]))


def strata_of(values, n=N_STRATA, n_min_per_bin=10):
    """Quantile bins of orbit significance with at least n_min_per_bin hosts each (a single bin for fewer hosts)."""
    values = np.asarray(values, float)
    if not np.all(np.isfinite(values)):
        raise ValueError('orbit significance contains NaN or infinite values')
    n_bins = min(n, len(values) // n_min_per_bin)
    if n_bins <= 1:
        return np.zeros(len(values), dtype=int)
    return pd.qcut(values, n_bins, labels=False, duplicates='drop')


def _perm_chunk(args):
    x, y, blocks, seed, n = args
    first, second = np.triu_indices(len(x), 1)
    rng = np.random.default_rng(seed)
    out = np.empty(n)
    dy = y[second] - y[first]
    for k in range(n):
        xp = x.copy()
        for idx in blocks:
            xp[idx] = x[rng.permutation(idx)]
        dx = xp[second] - xp[first]
        ok = dx != 0
        out[k] = np.median(dy[ok] / dx[ok])
    return out


def permutation_test(x, y, strata, n_perm=100_000, seed=0, n_chunks=50):
    """Theil-Sen slope, sd of the permuted slopes, one-sided p = (k+1)/(B+1), and the equivalent Gaussian sigma."""
    x = np.asarray(x, float)
    y = np.asarray(y, float)
    strata = np.asarray(strata)
    check_xy(x, y)
    if len(strata) != len(x):
        raise ValueError('strata and x differ in length')
    if int(n_perm) != n_perm or n_perm < 1:
        raise ValueError('n_perm must be a positive integer')
    blocks = [np.where(strata == s)[0] for s in np.unique(strata)]
    obs = theil_sen(x, y)
    per = int(np.ceil(n_perm / n_chunks))
    with mp.get_context('fork').Pool(N_CPU) as pool:
        null = np.concatenate(pool.map(_perm_chunk, [(x, y, blocks, seed * 1000 + k, per) for k in range(n_chunks)]))
    if not np.all(np.isfinite(null)):
        raise ValueError('%d permuted slopes are not finite' % int(np.sum(~np.isfinite(null))))
    k = int(np.sum(null >= obs))
    p = (k + 1) / (len(null) + 1)
    return {'slope': obs, 'perm_sd': float(null.std()), 'perm_mean': float(null.mean()), 'k': k, 'B': int(len(null)), 'p': p, 'sigma': float(norm.isf(p))}


def slope_test(d, column='amp_resid', n_perm=100_000, seed=0):
    return permutation_test(d.log_sin_i.values, d[column].values, strata_of(d.significance.values), n_perm, seed)


def json_safe(obj):
    """NaN and infinities become null, so that the files are standard JSON; the caller documents why a value is missing."""
    if isinstance(obj, dict):
        return {k: json_safe(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [json_safe(v) for v in obj]
    if isinstance(obj, (float, np.floating)):
        return float(obj) if np.isfinite(obj) else None
    if isinstance(obj, np.integer):
        return int(obj)
    if isinstance(obj, np.bool_):
        return bool(obj)
    return obj


def save_json(name, obj):
    import json
    path = OUT / name
    tmp = path.with_suffix('.tmp')
    tmp.write_text(json.dumps(json_safe(obj), indent=1, allow_nan=False, default=float))
    tmp.replace(path)
    return path
