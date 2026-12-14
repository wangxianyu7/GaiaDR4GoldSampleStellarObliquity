"""Simulated amplitude slopes for a grid of obliquity dispersions (Section 3.3 and Appendix D).

For each dispersion sigma, the obliquities follow a Fisher distribution (kappa = sigma^-2, sigma in rad) about the orbit normal,
with a random azimuth. The true orbital inclination scatters about the Gaia value by its error. An active host has a rotation
period P drawn from the field period distribution reweighted by the inverse detection probability (common.twin_log_periods,
common.period_weights) and the latent log amplitude y* = g.z + c_P (log10 P - 1.1) + beta log10 sin i_star + s eps; it is
detected when y* exceeds the TESS threshold. The simulated residual is y* - g.z - c_P (log10 P - 1.1): field stars with the
same covariates and period and isotropic spins define the reference, as the data are matched in period. --no_period uses
the fits without period (nuisance_*_noperiod.json; the first submission version).
The selection parameters g, s and the activity parameters are the posterior medians of the fit at this beta
(data/selection/draws/, common.selection_medians), z = (1, T - 12, (Teff - 4700)/500) (common.selection_covariates), and the threshold from
data/selection/detection_threshold.json (2.5th percentile of field log amplitudes in 0.5-mag bins).
With --nuisance draws each simulated sample instead uses a random posterior draw of the selection parameters refitted at this
beta on the amplitude-test hosts, which marginalises the simulated slopes over the uncertainty of the selection model.
With --reference detected the median simulated amplitude of detected field stars with the covariates of each host and isotropic
spins is subtracted, as the field-star reference of the data does (Appendix D).
Each simulated sample is measured like the data (Theil-Sen slope of the detected hosts).

Usage (from the top-level directory):
    python code/12_simulate_slopes.py --set giant_planets --beta 1.0
    python code/12_simulate_slopes.py --set giant_planets --beta 1.0 --scatter 0.18 --tag s0.18      # sensitivity variants
    python code/12_simulate_slopes.py --set giant_planets --beta 1.0 --grid fine --tag fine           # 1-deg grid below 40 deg
Sets: giant_planets, brown_dwarfs, q_below_0.1 (each group with its own selection model), stellar_companions.
Writes outputs/sims/slopes_<set>_beta<beta>[_<tag>].json"""
import argparse
import json
from pathlib import Path
import multiprocessing as mp
import time

import numpy as np

from common import DATA, OUT, PROT_MIN, N_CPU, LOG_P_CENTRE, groups, quality_bad, kept_if_detected, amplitude_hosts, theil_sen, selection_covariates, twin_log_periods, period_weights

parser = argparse.ArgumentParser()
parser.add_argument('--set', required=True, choices=['giant_planets', 'brown_dwarfs', 'q_below_0.1', 'stellar_companions'])
parser.add_argument('--beta', type=float, default=1.0)
parser.add_argument('--nsim', type=int, default=1000)
parser.add_argument('--scatter', type=float, default=None, help='replace the fitted scatter s (dex)')
parser.add_argument('--shift', type=float, default=0.0, help='shift of the mean log amplitude relative to the threshold (dex)')
parser.add_argument('--grid', choices=['standard', 'fine'], default='standard')
parser.add_argument('--percentile', choices=['2.5', '1.0'], default='2.5', help='percentile of the field amplitudes used as the detection threshold')
parser.add_argument('--nuisance', choices=['median', 'draws'], default='median',
                    help="'median': posterior medians of the fit at this beta (Table 1). 'draws': every simulated sample uses a random posterior "
                         "draw of the selection parameters refitted at this beta (data/selection/draws/, fit_selection.py)")
parser.add_argument('--reference', choices=['none', 'detected'], default='none',
                    help="'detected': subtract from every simulated amplitude the median of detected field stars with the covariates of "
                         "the host and isotropic spins under the same model, as the field-star reference of the data does")
parser.add_argument('--no_period', action='store_true', help='selection model without rotation period (first submission version)')
parser.add_argument('--cut', type=float, default=0.0, help='keep only hosts whose log amplitude exceeds the TESS threshold by this margin (dex), in data and simulations alike')
parser.add_argument('--ecc', choices=['all', 'low', 'high'], default='all', help='only hosts with e < 0.4 (low) or e >= 0.4 (high), Section 5.2')
parser.add_argument('--tag', default='')
parser.add_argument('--gamma_act', type=float, default=0.0,
                    help='Appendix B.3: logit of the probability that a host is active raised by gamma_act * (sin i_orb - 0.75)')
parser.add_argument('--gamma_thr', type=float, default=0.0,
                    help='Appendix B.3: detection threshold lowered by gamma_thr * (sin i_orb - 0.75) dex')
parser.add_argument('--mix', action='store_true',
                    help='Section 5.2: the grid is the isotropic fraction in percent (0-100) of a mixture of isotropic spins and an aligned component of dispersion --sigma_al')
parser.add_argument('--sigma_al', type=float, default=10.0, help='dispersion (deg) of the aligned component in --mix')
parser.add_argument('--gamma_act_bd', type=float, default=None,
                    help='Appendix B.3: gamma_act for the brown-dwarf hosts, calibrated on their own detected fractions (default: --gamma_act)')
parser.add_argument('--gamma_thr_bd', type=float, default=None,
                    help='Appendix B.3: gamma_thr for the brown-dwarf hosts, calibrated on their own detected fractions (default: --gamma_thr)')
parser.add_argument('--fractions', action='store_true',
                    help='instead of slopes, record the detected fractions of hosts with orbital inclinations above and below 60 deg')
parser.add_argument('--overwrite', action='store_true', help='allow replacing an existing file made with more simulations')
args = parser.parse_args()
if (args.no_period or args.nuisance != 'median' or args.reference != 'none' or args.percentile != '2.5' or args.scatter is not None or args.shift != 0.0 or args.grid != 'standard' or args.ecc != 'all' or args.cut != 0.0 or args.gamma_act != 0.0 or args.gamma_thr != 0.0 or args.gamma_act_bd is not None or args.gamma_thr_bd is not None or args.mix or args.fractions) and not args.tag:
    parser.error('give --tag for any variant, so that the files of the adopted analysis are not overwritten')

PARTS_OF = {'giant_planets': ['giant_planets'], 'brown_dwarfs': ['brown_dwarfs'], 'q_below_0.1': ['giant_planets', 'brown_dwarfs'],
            'stellar_companions': ['stellar_companions']}
THRESHOLD = json.loads(Path(DATA / 'selection' / 'detection_threshold.json').read_text())[args.percentile]
G = groups()


REFERENCE_GRID = np.linspace(-4.0, 4.0, 161)       # (mean log amplitude - threshold), dex


def detected_reference_table(s, n_field=20000, seed=12345):
    """Median simulated amplitude of detected isotropic field stars versus distance of the mean above the threshold.

    The field-star reference of the data is the median of detected rotators matched in Teff, period and T mag, which this
    term reproduces in the simulation (Appendix D).

    Parameters
    ----------
    s : float
        Scatter of the latent log10 amplitude, dex.
    n_field : int
        Number of simulated field stars.
    seed : int
        Seed of the random generator (fixed, so the table is identical across workers).

    Returns
    -------
    ndarray, shape (len(REFERENCE_GRID),)
        Median of beta log10 sin i + s eps over detected stars, dex, without the covariate and period terms.
        NaN where fewer than 50 stars are detected.
    """
    rng = np.random.default_rng(seed)
    response = args.beta * np.log10(np.clip(np.sqrt(1.0 - rng.uniform(-1, 1, n_field) ** 2), 1e-3, 1)) + s * rng.normal(size=n_field)
    table = np.full(len(REFERENCE_GRID), np.nan)
    for k, distance in enumerate(REFERENCE_GRID):
        kept = response[distance + response > 0]
        if len(kept) >= 50:
            table[k] = np.median(kept)
    return table


PARTS = []
observed_parts = []
for name in PARTS_OF[args.set]:
    h = G[name]
    h = h[~quality_bad(h)].reset_index(drop=True)
    h_group = h                                          # the whole group: v_tan is standardised over it, as in fit_selection.py
    if args.ecc != 'all':
        h = h[(h.eccentricity < 0.4) == (args.ecc == 'low')].reset_index(drop=True)
    fit_file = json.loads((DATA / 'selection' / 'draws' / ('nuisance_%s_beta%.2f%s.json' % (name, args.beta, '_noperiod' if args.no_period else ''))).read_text())
    if args.nuisance == 'median':
        nu = {k: np.array([v]) for k, v in fit_file['median'].items()}
    else:
        nu = {k: np.array(v) for k, v in fit_file['draws'].items()}
    if 'cP' not in nu:
        nu['cP'] = np.zeros_like(nu['log_s'])
    fit = h_group[kept_if_detected(h_group) & ~((h_group.rot_detected == 1) & (h_group.prot < PROT_MIN))]      # the hosts of the selection fit, which standardises v_tan the same way
    cov = selection_covariates(h)
    vel = np.nan_to_num((h.vtan.values - np.nanmean(fit.vtan.values)) / np.nanstd(fit.vtan.values))
    # one row per posterior draw of the selection parameters (a single row for the medians)
    mean0 = np.column_stack([nu['g%d' % k] for k in range(cov.shape[1])]) @ cov.T + args.shift
    s = np.exp(nu['log_s']) if args.scatter is None else np.full(len(nu['log_s']), args.scatter)
    p_active = 1.0 / (1.0 + np.exp(-(nu['a0'][:, None] + nu['a1'][:, None] * vel[None, :])))
    level = np.interp(h.t4_Tmag.values, THRESHOLD['tmag'], THRESHOLD['log_amp'])
    twins = twin_log_periods(h) - LOG_P_CENTRE                       # (hosts, K), relative to LOG_P_CENTRE
    PARTS.append(dict(name=name, inc=h.inclination.values, err=h.inclination_error.fillna(0).values, mean0=mean0, s=s, c_p=nu['cP'], p_active=p_active,
                      level=level, kept=kept_if_detected(h).values, twins=twins,
                      short=((h.rot_detected == 1) & (h.prot < PROT_MIN)).values))   # detected below 1 d: left out of the detection test, as in the selection fit
    observed = amplitude_hosts(G[name])
    if args.ecc != 'all':
        observed = observed[(observed.eccentricity < 0.4) == (args.ecc == 'low')]
    if args.cut != 0.0:
        margin = np.log10(observed.amp_pct.values) - np.interp(observed.t4_Tmag.values, THRESHOLD['tmag'], THRESHOLD['log_amp'])
        observed = observed[margin > args.cut]
    observed_parts.append(observed)
obs_x = np.concatenate([d.log_sin_i.values for d in observed_parts])
obs_y = np.concatenate([d.amp_resid.values for d in observed_parts])
OBSERVED = theil_sen(obs_x, obs_y)


_CACHE = {}


def period_cdf(part_index, draw):
    """Cumulative weights of the period nodes of each host for one draw of the selection parameters.

    Parameters
    ----------
    part_index : int
        Index of the group in PARTS.
    draw : int
        Index of the posterior draw of the selection parameters (0 for the medians).

    Returns
    -------
    ndarray, shape (hosts, N_TWINS)
        Cumulative sum over nodes of common.period_weights, ending at 1 for each host.

    Notes
    -----
    Cached per worker process in _CACHE.
    """
    key = (part_index, draw)
    if key not in _CACHE:
        part = PARTS[part_index]
        w = period_weights(part['mean0'][draw], part['c_p'][draw], part['s'][draw], args.beta, part['level'], part['twins'] + LOG_P_CENTRE)
        _CACHE[key] = np.cumsum(w, axis=1)
    return _CACHE[key]


def reference_table(part_index, draw):
    """Detected-field reference table for one group and one draw of the selection parameters (Appendix D).

    Parameters
    ----------
    part_index : int
        Index of the group in PARTS.
    draw : int
        Index of the posterior draw (selects the scatter s).

    Returns
    -------
    ndarray, shape (len(REFERENCE_GRID),)
        Output of detected_reference_table, dex, cached per worker in _CACHE.
    """
    key = ('reference', part_index, draw)
    if key not in _CACHE:
        _CACHE[key] = detected_reference_table(PARTS[part_index]['s'][draw])
    return _CACHE[key]


def one(task):
    """Simulate one sample of hosts at one grid point and measure it like the data (Section 3.3).

    Parameters
    ----------
    task : tuple
        truth : int or str
            Obliquity dispersion in deg, 'iso' for isotropic spins, or with --mix the isotropic fraction in percent.
        seed : int
            Seed of this sample, max(10000, nsim) * grid index + sample index.

    Returns
    -------
    tuple
        truth, as given, and the Theil-Sen slope of the simulated residual against log10 sin i of the detected hosts
        (dex per dex), or with --fractions the detected fraction above minus below 60 deg inclination.
        NaN if at most 5 hosts are detected or a fraction is undefined.
    """
    truth, seed = task
    rng = np.random.default_rng(seed)
    xs = []
    ys = []
    for part_index, part in enumerate(PARTS):
        inc, inc_err, level, kept = part['inc'], part['err'], part['level'], part['kept']
        n = len(inc)
        draw = rng.integers(len(part['s']))
        mean0, s, p_active, c_p = part['mean0'][draw], part['s'][draw], part['p_active'][draw], part['c_p'][draw]
        cdf = period_cdf(part_index, draw)
        node = np.minimum((cdf < rng.random((n, 1)) * cdf[:, -1:]).sum(axis=1), cdf.shape[1] - 1)
        period_term = c_p * part['twins'][np.arange(n), node]
        reference = np.zeros(n)
        if args.reference == 'detected':
            reference = np.interp(mean0 + period_term - level, REFERENCE_GRID, reference_table(part_index, draw), left=np.nan, right=np.nan)
        i_true = np.deg2rad(inc + inc_err * rng.normal(size=n))
        if args.mix:
            kappa = 1.0 / np.deg2rad(args.sigma_al) ** 2
            u = rng.random(n)
            cos_psi = np.clip(1.0 + np.log(u + (1.0 - u) * np.exp(-2.0 * kappa)) / kappa, -1, 1)
            iso = rng.random(n) < truth / 100.0
            cos_psi[iso] = rng.uniform(-1, 1, iso.sum())
        elif truth == 'iso':
            cos_psi = rng.uniform(-1, 1, n)
        elif truth == 0:
            cos_psi = np.ones(n)
        else:
            kappa = 1.0 / np.deg2rad(truth) ** 2
            u = rng.random(n)
            cos_psi = np.clip(1.0 + np.log(u + (1.0 - u) * np.exp(-2.0 * kappa)) / kappa, -1, 1)
        sin_psi = np.sqrt(1 - cos_psi ** 2)
        cos_star = cos_psi * np.cos(i_true) + sin_psi * np.sin(i_true) * np.cos(2 * np.pi * rng.random(n))
        beta_log_sin_star = args.beta * np.log10(np.clip(np.sqrt(np.clip(1 - cos_star ** 2, 0, 1)), 1e-3, 1))
        noise = s * rng.normal(size=n)
        sin_orb = np.abs(np.sin(np.deg2rad(inc)))
        is_bd = part['name'] == 'brown_dwarfs'
        gamma_act = args.gamma_act_bd if (is_bd and args.gamma_act_bd is not None) else args.gamma_act
        gamma_thr = args.gamma_thr_bd if (is_bd and args.gamma_thr_bd is not None) else args.gamma_thr
        p_act = p_active if gamma_act == 0 else 1.0 / (1.0 + (1.0 / p_active - 1.0) * np.exp(-gamma_act * (sin_orb - 0.75)))
        threshold = level + args.cut - gamma_thr * (sin_orb - 0.75)
        detected = (rng.random(n) < p_act) & (mean0 + period_term + beta_log_sin_star + noise > threshold) & kept & np.isfinite(reference)
        if args.fractions:
            folded = np.mod(inc, 180.0)
            edge = np.where(folded > 90, 180 - folded, folded) >= 60
            use = kept & ~part['short']
            xs.append(np.array([detected[edge & use].sum(), (edge & use).sum(), detected[~edge & use].sum(), (~edge & use).sum()]))
            continue
        xs.append(np.log10(np.clip(np.abs(np.sin(np.deg2rad(inc))), 1e-3, 1))[detected])
        ys.append((beta_log_sin_star + noise - reference)[detected])
    if args.fractions:
        c = np.sum(xs, axis=0)
        return truth, float(c[0] / c[1] - c[2] / c[3]) if c[1] and c[3] else np.nan
    x = np.concatenate(xs)
    y = np.concatenate(ys)
    return truth, theil_sen(x, y) if len(x) > 5 else np.nan


if __name__ == '__main__':
    if args.mix:
        truths = list(range(0, 101, 5))
    elif args.grid == 'standard':
        truths = list(range(0, 42, 2)) + [45, 50, 55, 60, 70, 80, 90, 100, 120, 150, 180, 'iso']
    else:
        truths = list(range(0, 41, 1)) + [45, 50, 55, 60, 70, 80, 90, 100, 120, 150, 180, 'iso']
    start = time.time()
    stride = max(10_000, args.nsim)          # seeds never overlap between grid points
    tasks = [(t, stride * k + r) for k, t in enumerate(truths) for r in range(args.nsim)]
    with mp.get_context('fork').Pool(N_CPU) as pool:
        res = pool.map(one, tasks, chunksize=50)
    sims = {str(t): [round(float(v), 4) for tt, v in res if tt == t and np.isfinite(v)] for t in truths}
    # a simulated sample fails when it has too few detected hosts for a slope; the distributions are conditional on success,
    # so the number of failures is recorded and a grid point with more than 5% failures stops the run
    valid = {k: len(v) for k, v in sims.items()}
    bad = {k: n for k, n in valid.items() if n < 0.95 * args.nsim}
    if bad:
        raise SystemExit('too many failed simulated samples (valid of %d): %s' % (args.nsim, bad))
    (OUT / 'sims').mkdir(exist_ok=True)
    name = '%s_%s_beta%.2f%s.json' % ('fractions' if args.fractions else 'slopes', args.set, args.beta, ('_' + args.tag) if args.tag else '')
    target = OUT / 'sims' / name
    if target.exists() and not args.overwrite:
        previous = json.loads(Path(target).read_text())['meta'].get('nsim', 0)
        if previous > args.nsim:
            raise SystemExit('%s holds %d simulations per point; refusing to replace it with %d (use --tag or --overwrite)' % (target, previous, args.nsim))
    meta = {'set': args.set, 'beta': args.beta, 'nsim': args.nsim, 'period': not args.no_period, 'scatter': args.scatter, 'shift': args.shift, 'grid': args.grid,
            'nuisance': args.nuisance, 'ecc': args.ecc, 'cut': args.cut, 'percentile': args.percentile, 'reference': args.reference, 'gamma_act': args.gamma_act, 'gamma_thr': args.gamma_thr, 'gamma_act_bd': args.gamma_act_bd, 'gamma_thr_bd': args.gamma_thr_bd, 'mix': args.mix, 'sigma_al': args.sigma_al, 'seed_scheme': 'max(10000, nsim) * grid index + sample index',
            'valid_per_point': valid, 'scatter_used': [float(np.median(p['s'])) for p in PARTS], 'c_P_used': [float(np.median(p['c_p'])) for p in PARTS]}
    tmp = target.with_suffix('.tmp')
    with open(tmp, 'w') as handle:
        json.dump({'observed': OBSERVED, 'meta': meta, 'sims': sims}, handle)
    tmp.replace(target)
    print('%s: observed slope %.3f | aligned %.3f | isotropic %.3f | %d sims in %.0f s -> outputs/sims/%s' % (
        args.set, OBSERVED, np.mean(sims['0']), np.mean(sims['100' if args.mix else 'iso']), len(res), time.time() - start, name), flush=True)
