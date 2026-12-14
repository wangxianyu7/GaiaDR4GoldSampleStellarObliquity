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
    """Read data/sample.csv and add the companion-to-host mass ratio q.

    Returns
    -------
    sample : pandas.DataFrame
        One row per Gaia DR4 orbit (built by code/03_build_sample.py), with the added column
        q = m2_dark / MJ_PER_MSUN / m1_g_rp_eem (dimensionless) and source_id cast to int64.

    Notes
    -----
    source_id is kept as int64 because the 19-digit Gaia identifiers are corrupted by float64.
    """
    sample = pd.read_csv(DATA / 'sample.csv')
    sample['q'] = sample.m2_dark / MJ_PER_MSUN / sample.m1_g_rp_eem
    sample['source_id'] = sample.source_id.astype('int64')
    return sample


def gold_all(sample=None):
    """Select all gold-sample hosts below 120 MJ, whether or not TARS searched them, including resolved wide binaries (1800 hosts).

    Parameters
    ----------
    sample : pandas.DataFrame, optional
        Table as returned by load_sample. Read from disk if None.

    Returns
    -------
    pandas.DataFrame
        Copy of the rows with gold True and m2_dark < GOLD_MASS_MAX (MJ).
    """
    s = load_sample() if sample is None else sample
    return s[s.gold & (s.m2_dark < GOLD_MASS_MAX)].copy()


def gold_searched_all(sample=None):
    """Select gold-sample hosts below 120 MJ that TARS searched, including members of resolved wide binaries (1753 hosts).

    Parameters
    ----------
    sample : pandas.DataFrame, optional
        Table as returned by load_sample. Read from disk if None.

    Returns
    -------
    pandas.DataFrame
        Copy of the rows with searched and gold True and m2_dark < GOLD_MASS_MAX (MJ).
    """
    s = load_sample() if sample is None else sample
    return s[s.searched & s.gold & (s.m2_dark < GOLD_MASS_MAX)].copy()


def wide_binary_ids():
    """Return the hosts that are members of a resolved wide binary (El-Badry, Rix & Heintz 2021, chance-alignment probability below 0.1).

    Returns
    -------
    set of int
        Gaia DR4 source_id of every host flagged wide_binary in data/wide_binaries/gold_wide_binaries.csv
        (written by code/05_wide_binaries.py).
    """
    table = pd.read_csv(DATA / 'wide_binaries' / 'gold_wide_binaries.csv', dtype={'source_id': 'int64'})
    return set(table.loc[table.wide_binary, 'source_id'])


def gold_searched(sample=None):
    """Return the sample of the Letter: searched gold-sample hosts below 120 MJ that are not members of a resolved wide binary.

    Section 2.

    Parameters
    ----------
    sample : pandas.DataFrame, optional
        Table as returned by load_sample. Read from disk if None.

    Returns
    -------
    pandas.DataFrame
        Copy of gold_searched_all(sample) without the source_id values in wide_binary_ids().
    """
    g = gold_searched_all(sample)
    return g[~g.source_id.astype('int64').isin(wide_binary_ids())].copy()


def groups(sample=None, include_wide_binaries=False):
    """Split the sample into the mass-ratio groups of the Letter.

    Section 2: giant planets q < Q_GP, brown dwarfs Q_GP <= q < Q_STARS, stellar companions q >= Q_STARS,
    plus the union of the first two (q < Q_STARS).

    Parameters
    ----------
    sample : pandas.DataFrame, optional
        Table as returned by load_sample. Read from disk if None.
    include_wide_binaries : bool, default False
        If True, start from gold_searched_all (keeps wide-binary members), else from gold_searched.

    Returns
    -------
    dict of str to pandas.DataFrame
        Keys 'giant_planets', 'brown_dwarfs', 'q_below_0.1', 'stellar_companions' (see GROUP_NAMES).
    """
    g = gold_searched_all(sample) if include_wide_binaries else gold_searched(sample)
    return {
        'giant_planets': g[g.q < Q_GP],
        'brown_dwarfs': g[(g.q >= Q_GP) & (g.q < Q_STARS)],
        'q_below_0.1': g[g.q < Q_STARS],
        'stellar_companions': g[g.q >= Q_STARS],
    }


def quality_bad(h):
    """Flag detected hosts removed by the two quality rules.

    Rule 1: TARS period < RULE1_PERIOD (d) with at least one TARS contaminating source.
    Rule 2: median TESS contamination ratio > RULE2_CONTAM.

    Parameters
    ----------
    h : pandas.DataFrame
        Hosts with columns rot_detected, prot (d), final_n_contams and tess_contamratio.

    Returns
    -------
    pandas.Series of bool, length len(h)
        True for hosts with a detected rotation period that fail rule 1 or rule 2.

    Notes
    -----
    Missing final_n_contams and tess_contamratio count as 0, so they never trigger a rule.
    """
    rule1 = (h.prot < RULE1_PERIOD) & (h.final_n_contams.fillna(0) > 0)
    rule2 = h.tess_contamratio.fillna(0) > RULE2_CONTAM
    return (h.rot_detected == 1) & (rule1 | rule2)


def selection_covariates(h):
    """Build the covariates z of the selection model: intercept, TESS magnitude and effective temperature.

    Section 3.3. The sector count and the orbit significance were tested as further covariates and dropped:
    they changed the dispersions by < 1 deg.

    Parameters
    ----------
    h : pandas.DataFrame
        Hosts with columns t4_Tmag (mag) and t4_teff (K).

    Returns
    -------
    ndarray, shape (n, 3)
        Columns 1, T - 12 (mag) and (Teff - 4700 K) / 500 K.
    """
    return np.column_stack([np.ones(len(h)), h.t4_Tmag.values - 12.0, (h.t4_teff.values - 4700.0) / 500.0])


def selection_medians(group, beta):
    """Read the posterior medians of the selection parameters of a group, fitted at this beta (code/selection_model/fit_selection.py).

    Parameters
    ----------
    group : str
        Group key, as in groups().
    beta : float
        Assumed slope of log10 amplitude on log10 sin i of the stellar inclination. Formatted with two decimals in the file name.

    Returns
    -------
    dict
        The 'median' entry of data/selection/draws/nuisance_<group>_beta<beta>.json (keys such as g0, g1, g2, log_s, cP).
    """
    import json
    path = DATA / 'selection' / 'draws' / ('nuisance_%s_beta%.2f.json' % (group, beta))
    return json.loads(Path(path).read_text())['median']


# ---- rotation period in the selection model (Section 3.3) ----
LOG_P_CENTRE = 1.1             # log10 P (d) about which the period dependence of the amplitude is centred
N_TWINS = 200                  # field rotators nearest in Teff and T mag that supply the period distribution of a host
ISO_LOG_SIN = np.log10(np.sqrt(1 - ((np.arange(16) + 0.5) / 16) ** 2))     # isotropic inclinations, cos i uniform
_TWIN_FIELD = {}


def twin_log_periods(h, k=N_TWINS):
    """Return the log10 periods of the k TARS field rotators nearest to each host in (Teff / 100 K, T / 0.3 mag).

    Section 3.3. The pool is the amplitude references (single period, RUWE < 1.25) with periods of PROT_MIN to 40 d.

    Parameters
    ----------
    h : pandas.DataFrame
        Hosts with columns t4_teff (K) and t4_Tmag (mag).
    k : int, default N_TWINS
        Number of field rotators per host.

    Returns
    -------
    ndarray, shape (n_hosts, k)
        log10 of the TARS adopted period (d) of each neighbour.

    Notes
    -----
    These are periods of detected field rotators. The selection model reweights them by the inverse probability of
    detection (period_weights) to obtain the period distribution of active hosts. The KD-tree is built once and cached
    in the module-level _TWIN_FIELD.
    """
    from scipy.spatial import cKDTree
    if not _TWIN_FIELD:
        field = pd.read_parquet(DATA / 'tars' / 'tars_field_rotators.parquet')
        field = field[(field.ruwe < 1.25) & (~field.flag_multiple_periods.astype(bool)) & field.adopted_period.between(PROT_MIN, 40)]
        _TWIN_FIELD['tree'] = cKDTree(np.column_stack([field.teff.values / 100.0, field.Tmag.values / 0.3]))
        _TWIN_FIELD['log_p'] = np.log10(field.adopted_period.values)
    _, index = _TWIN_FIELD['tree'].query(np.column_stack([h.t4_teff.values / 100.0, h.t4_Tmag.values / 0.3]), k=k)
    return _TWIN_FIELD['log_p'][index]


def period_weights(mean0, c_p, s, beta, level, log_p):
    """Weight the period nodes so that the detected-field period distribution becomes that of active hosts.

    Section 3.3. The weight is the inverse probability that a star with this period and isotropic orientation is
    detected, normalised per host.

    Parameters
    ----------
    mean0 : ndarray, shape (n_hosts,)
        Mean latent log10 amplitude of each host from the covariates (z . g).
    c_p : float
        Slope of the latent log10 amplitude on log10 P, centred at LOG_P_CENTRE.
    s : float
        Scatter of the latent log10 amplitude (dex).
    beta : float
        Slope of the latent log10 amplitude on log10 sin i of the stellar inclination.
    level : ndarray, shape (n_hosts,)
        Detection threshold in log10 amplitude of each host (interpolated in TESS magnitude).
    log_p : ndarray, shape (n_hosts, n_nodes)
        log10 period (d) of each node, e.g. from twin_log_periods.

    Returns
    -------
    ndarray, shape (n_hosts, n_nodes)
        Non-negative weights that sum to 1 along axis 1.

    Notes
    -----
    The detection probability is averaged over 16 isotropic inclinations (ISO_LOG_SIN) and clipped at 1e-6 before inversion.
    """
    from scipy.special import ndtr
    mean = mean0[:, None, None] + c_p * (log_p[:, :, None] - LOG_P_CENTRE) + beta * ISO_LOG_SIN[None, None, :]
    p_detect = ndtr((mean - level[:, None, None]) / s).mean(axis=2)
    w = 1.0 / np.clip(p_detect, 1e-6, None)
    return w / w.sum(axis=1, keepdims=True)


def kept_if_detected(h):
    """Flag hosts that the quality rules would keep if their rotation were detected.

    Used by the simulations (Section 3.3), which may "detect" hosts that are undetected in the data.

    Parameters
    ----------
    h : pandas.DataFrame
        Hosts with the columns needed by quality_bad.

    Returns
    -------
    pandas.Series of bool, length len(h)
        True for hosts kept by both rules.

    Notes
    -----
    Rule 2 (contamination ratio) applies to every host. Rule 1 needs the detected period, which the simulations do not
    model, so it is applied only to the hosts detected in the data.
    """
    return ~quality_bad(h) & ~(h.tess_contamratio.fillna(0) > RULE2_CONTAM)


def amplitude_hosts(h):
    """Select the hosts of the amplitude test.

    Section 3: a detected TARS period of at least PROT_MIN (d), a finite amplitude residual, and not removed by quality_bad.

    Parameters
    ----------
    h : pandas.DataFrame
        Hosts with columns rot_detected, prot (d), amp_resid (dex) and those needed by quality_bad.

    Returns
    -------
    pandas.DataFrame
        The selected rows, with a fresh 0..n-1 index.
    """
    d = h[(h.rot_detected == 1) & (h.prot >= PROT_MIN) & h.amp_resid.notna()]
    return d[~quality_bad(d)].reset_index(drop=True)


def check_xy(x, y):
    """Raise for input on which the slope or its significance is undefined, instead of returning NaN or a spurious p-value.

    Parameters
    ----------
    x : array_like, shape (n,)
        Predictor values (log10 sin i in the Letter).
    y : array_like, shape (n,)
        Response values (amplitude residual, dex, in the Letter).

    Returns
    -------
    None

    Raises
    ------
    ValueError
        If x and y differ in length, contain NaN or infinite values, or x has fewer than two distinct values.
    """
    if len(x) != len(y):
        raise ValueError('x and y differ in length (%d, %d)' % (len(x), len(y)))
    if not (np.all(np.isfinite(x)) and np.all(np.isfinite(y))):
        raise ValueError('x or y contains NaN or infinite values')
    if len(np.unique(x)) < 2:
        raise ValueError('fewer than two distinct x values: the slope is undefined')


def theil_sen(x, y):
    """Compute the Theil-Sen slope: the median of the pairwise slopes of y on x.

    The statistic of Section 3.

    Parameters
    ----------
    x : array_like, shape (n,)
        log10 sin i of the orbital inclination of each host.
    y : array_like, shape (n,)
        Amplitude residual of each host (dex), or any other response.

    Returns
    -------
    float
        Slope in units of y per unit of x.

    Notes
    -----
    Pairs with equal x are excluded. Input is checked by check_xy.
    """
    x = np.asarray(x, float)
    y = np.asarray(y, float)
    check_xy(x, y)
    first, second = np.triu_indices(len(x), 1)
    dx = x[second] - x[first]
    ok = dx != 0
    return float(np.median((y[second] - y[first])[ok] / dx[ok]))


def strata_of(values, n=N_STRATA, n_min_per_bin=10):
    """Assign hosts to quantile bins of orbit significance, the strata of the permutation test.

    Parameters
    ----------
    values : array_like, shape (n,)
        Astrometric orbit significance of each host.
    n : int, default N_STRATA
        Largest number of bins.
    n_min_per_bin : int, default 10
        Smallest number of hosts per bin. The number of bins is min(n, len(values) // n_min_per_bin).

    Returns
    -------
    ndarray of int, shape (n,)
        Bin label of each host. All zeros (a single bin) when fewer than two bins are possible.

    Notes
    -----
    Duplicate bin edges are dropped, so fewer than n bins may result.
    """
    values = np.asarray(values, float)
    if not np.all(np.isfinite(values)):
        raise ValueError('orbit significance contains NaN or infinite values')
    n_bins = min(n, len(values) // n_min_per_bin)
    if n_bins <= 1:
        return np.zeros(len(values), dtype=int)
    return pd.qcut(values, n_bins, labels=False, duplicates='drop')


def _perm_chunk(args):
    """Compute Theil-Sen slopes for one chunk of stratified permutations (worker of permutation_test).

    Parameters
    ----------
    args : tuple
        (x, y, blocks, seed, n) with
        x : ndarray, shape (m,)  log10 sin i of each host
        y : ndarray, shape (m,)  amplitude residual of each host (dex)
        blocks : list of ndarray of int  indices of the hosts in each stratum
        seed : int  seed of the numpy random generator of this chunk
        n : int  number of permutations in this chunk

    Returns
    -------
    ndarray, shape (n,)
        Theil-Sen slope after shuffling x within each block, once per permutation.

    Notes
    -----
    Pairs with equal permuted x are excluded, as in theil_sen.
    """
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
    """Test the Theil-Sen slope with a one-sided stratified permutation test.

    Section 3. x is shuffled within each stratum. The p-value is (k + 1) / (B + 1), where k counts permuted slopes >= the
    observed one, and it is quoted as the equivalent one-sided Gaussian sigma.

    Parameters
    ----------
    x : array_like, shape (n,)
        log10 sin i of the orbital inclination of each host.
    y : array_like, shape (n,)
        Amplitude residual of each host (dex).
    strata : array_like, shape (n,)
        Stratum label of each host (from strata_of).
    n_perm : int, default 100_000
        Requested number of permutations B. Rounded up to a multiple of n_chunks.
    seed : int, default 0
        Base seed. Chunk k uses seed * 1000 + k.
    n_chunks : int, default 50
        Number of chunks distributed over N_CPU worker processes.

    Returns
    -------
    dict
        slope (observed), perm_sd and perm_mean (sd and mean of the permuted slopes), k, B, p, sigma.

    Notes
    -----
    Uses the fork start method of multiprocessing, so it runs only where fork is available (Linux, macOS).
    """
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
    """Run permutation_test on log10 sin i and one column of a host table, stratified by orbit significance.

    Parameters
    ----------
    d : pandas.DataFrame
        Hosts with columns log_sin_i, significance and the response column.
    column : str, default 'amp_resid'
        Response column (amplitude residual, dex).
    n_perm : int, default 100_000
        Number of permutations.
    seed : int, default 0
        Base seed passed to permutation_test.

    Returns
    -------
    dict
        As returned by permutation_test.
    """
    return permutation_test(d.log_sin_i.values, d[column].values, strata_of(d.significance.values), n_perm, seed)


def json_safe(obj):
    """Convert an object to standard JSON types, with NaN and infinities turned into null.

    Parameters
    ----------
    obj : object
        Nested dicts, lists, tuples, numpy scalars or plain values.

    Returns
    -------
    object
        The same structure with numpy scalars as Python types and non-finite floats as None. Tuples become lists.

    Notes
    -----
    The caller documents why a value is missing.
    """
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
    """Write an object as JSON to outputs/, atomically.

    Parameters
    ----------
    name : str
        File name inside OUT.
    obj : object
        Content, passed through json_safe.

    Returns
    -------
    pathlib.Path
        Path of the written file.

    Notes
    -----
    The file is written to a .tmp sibling and then renamed, so an interrupted run leaves no partial file.
    """
    import json
    path = OUT / name
    tmp = path.with_suffix('.tmp')
    tmp.write_text(json.dumps(json_safe(obj), indent=1, allow_nan=False, default=float))
    tmp.replace(path)
    return path
