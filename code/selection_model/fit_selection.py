"""Fit of the selection model of the slope simulations, for a given amplitude exponent beta, on the same hosts as the
amplitude test (both quality rules applied).  Saves posterior draws of the selection parameters so that the simulations can
marginalise over them (Appendix C).

Model: an active host has log amplitude
    y = g . z + c_P (log10 P - 1.1) + beta log10 sin i_star + s eps,
z = (1, T - 12, (Teff - 4700)/500) (common.selection_covariates), activity probability logistic in the
standardised tangential velocity, detection when y exceeds the magnitude-dependent threshold; obliquities follow a Fisher
distribution whose dispersion is fitted with the prior of Fabrycky & Winn (2009).
Rotation period: the period distribution of an active host is that of the TARS field rotators nearest in Teff and T mag
(common.twin_log_periods), reweighted by the inverse probability that a star with that period and isotropic orientation is
detected (common.period_weights; the field rotators are themselves detected stars). A detected host enters with its TARS
period, an undetected host is marginalised over the period distribution. --no_period fits the model without period (c_P = 0,
the model of the first submission version) and writes nuisance_<group>_beta<beta>_noperiod.json.

Needs jax and numpyro (requirements.txt).  Run from the top-level directory:
    python code/selection_model/fit_selection.py --group giant_planets --beta 1.0
Writes data/selection/draws/nuisance_<group>_beta<beta>.json"""
import argparse
import json
import os
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from common import DATA, PROT_MIN, LOG_P_CENTRE, ISO_LOG_SIN, groups, kept_if_detected, selection_covariates, twin_log_periods

parser = argparse.ArgumentParser()
parser.add_argument('--group', required=True, choices=['giant_planets', 'brown_dwarfs', 'stellar_companions'])
parser.add_argument('--beta', type=float, default=1.0)
parser.add_argument('--warmup', type=int, default=1000)
parser.add_argument('--draws', type=int, default=2000)
parser.add_argument('--chains', type=int, default=4)
parser.add_argument('--keep', type=int, default=500, help='number of thinned posterior draws to save')
parser.add_argument('--nodes', type=int, default=80, help='integration nodes per host')
parser.add_argument('--no_period', action='store_true', help='model without rotation period (c_P = 0)')
args = parser.parse_args()

os.environ.setdefault('XLA_FLAGS', '--xla_force_host_platform_device_count=%d' % args.chains)
import jax
import jax.numpy as jnp
from jax.scipy.special import expit, ndtr
from jax.scipy.stats import norm as jax_norm
import numpyro
import numpyro.distributions as dist
from numpyro.infer import MCMC, NUTS

jax.config.update('jax_enable_x64', True)
numpyro.set_host_device_count(args.chains)

SETTINGS = json.loads((DATA / 'selection' / 'settings.json').read_text())
BOUNDS = SETTINGS['BOUNDS']          # uniform prior range of each selection parameter
THRESHOLD = json.loads((DATA / 'selection' / 'detection_threshold.json').read_text())['2.5']

# hosts: searched, quality rules applied to detected and undetected hosts alike (as in the simulations, common.kept_if_detected),
# detected periods below 1 d left out (as in the amplitude test)
hosts = groups()[args.group]
hosts = hosts[kept_if_detected(hosts)]
hosts = hosts[~((hosts.rot_detected == 1) & (hosts.prot < PROT_MIN))].reset_index(drop=True)
log_amp_all = np.log10(hosts.amp_pct.where(hosts.amp_pct > 0))
detected = (hosts.rot_detected.values == 1) & log_amp_all.notna().values
level = np.interp(hosts.t4_Tmag.values, THRESHOLD['tmag'], THRESHOLD['log_amp'])
log_amp = np.where(detected, log_amp_all.values, 0.0)
covariates = selection_covariates(hosts)
N_COVARIATES = covariates.shape[1]
velocity = np.nan_to_num((hosts.vtan.values - np.nanmean(hosts.vtan.values)) / np.nanstd(hosts.vtan.values))
rng = np.random.default_rng(1)
shape = (len(hosts), args.nodes)
inclination = np.deg2rad(hosts.inclination.values[:, None] + hosts.inclination_error.fillna(0).values[:, None] * rng.normal(size=shape))
twins = twin_log_periods(hosts)
period_nodes = twins[np.arange(len(hosts))[:, None], rng.integers(twins.shape[1], size=shape)] - LOG_P_CENTRE
period_obs = np.where(detected, np.log10(hosts.prot.where(hosts.prot > 0).fillna(10.0).values) - LOG_P_CENTRE, 0.0)
data = {'p_nodes': jnp.array(period_nodes), 'p_obs': jnp.array(period_obs), 'iso_log_sin': jnp.array(ISO_LOG_SIN),
        'uniform': jnp.array(rng.random(shape)), 'cos_azimuth': jnp.array(np.cos(2 * np.pi * rng.random(shape))),
        'cos_i': jnp.array(np.cos(inclination)), 'sin_i': jnp.array(np.sin(inclination)), 'covariates': jnp.array(covariates),
        'velocity': jnp.array(velocity), 'log_amp': jnp.array(log_amp),
        'threshold': jnp.array(level), 'detected': jnp.array(detected)}


def model(data):
    """Numpyro model of the selection likelihood of detected and undetected hosts at fixed beta (Appendix C).

    Parameters
    ----------
    data : dict of jax arrays
        'p_nodes' (hosts, nodes) log10 P - LOG_P_CENTRE of twin field rotators, 'p_obs' (hosts,) same for the TARS
        period (0 if undetected), 'iso_log_sin' (16,) isotropic log10 sin i, 'uniform' (hosts, nodes) uniform deviates
        for the Fisher draw, 'cos_azimuth' (hosts, nodes) cos of the spin azimuth, 'cos_i', 'sin_i' (hosts, nodes) of the
        orbital inclination draws, 'covariates' (hosts, 3) z, 'velocity' (hosts,) standardised v_tan, 'log_amp' (hosts,)
        log10 amplitude in percent (0 if undetected), 'threshold' (hosts,) detection threshold in log10 percent,
        'detected' (hosts,) bool.

    Returns
    -------
    None
        Samples scale (deg), g0..g2, log_s, cP, a0, a1 and adds the log likelihood as a numpyro factor.

    Notes
    -----
    The Fabrycky & Winn prior on kappa = scale^-2 is applied in scale with the Jacobian 2 scale^-3 (scale in rad).
    The fixed deviates in data make the integrand deterministic in the parameters.
    """
    scale =numpyro.sample('scale', dist.Uniform(0.01, 180.0))                   # dispersion in degrees
    scale_rad = jnp.deg2rad(scale)
    numpyro.factor('prior_kappa', -0.75 * jnp.log1p(scale_rad ** -4) - 3 * jnp.log(scale_rad))
    g = jnp.stack([numpyro.sample('g%d' % k, dist.Uniform(*BOUNDS['g%d' % k])) for k in range(N_COVARIATES)])
    log_s = numpyro.sample('log_s', dist.Uniform(*BOUNDS['log_s']))
    c_p = 0.0 if args.no_period else numpyro.sample('cP', dist.Uniform(*BOUNDS['cP']))
    a0 = numpyro.sample('a0', dist.Uniform(*BOUNDS['a0']))
    a1 = numpyro.sample('a1', dist.Uniform(*BOUNDS['a1']))
    kappa = 1.0 / scale_rad ** 2
    u = data['uniform']
    cos_psi = jnp.clip(1.0 + jnp.log(u + (1.0 - u) * jnp.exp(-2.0 * kappa)) / kappa, -1.0, 1.0)
    sin_psi = jnp.sqrt(jnp.clip(1.0 - cos_psi ** 2, 0.0, 1.0))
    cos_star = cos_psi * data['cos_i'] + sin_psi * data['sin_i'] * data['cos_azimuth']
    log_sin_star = jnp.log10(jnp.clip(jnp.sqrt(jnp.clip(1.0 - cos_star ** 2, 0.0, 1.0)), 1e-3, 1.0))
    mean0 = data['covariates'] @ g
    s = jnp.exp(log_s)
    active = expit(a0 + a1 * data['velocity'])
    threshold = data['threshold'][:, None]

    def p_detect_isotropic(period):
        """Probability that an active star with this period and isotropic orientation is detected.

        Parameters
        ----------
        period : jax array, shape (hosts, k)
            log10 P (d) relative to LOG_P_CENTRE.

        Returns
        -------
        jax array, shape (hosts, k)
            Detection probability averaged over the 16 isotropic inclination nodes.
        """
        # probability that a star with this period (relative to LOG_P_CENTRE) and isotropic orientation is detected
        mean = (mean0[:, None] + c_p * period)[:, :, None] + args.beta * data['iso_log_sin'][None, None, :]
        return ndtr((mean - threshold[:, :, None]) / s).mean(axis=2)

    # weights of the period nodes: field (detected) period distribution divided by the detection probability
    weights = 1.0 / jnp.clip(p_detect_isotropic(data['p_nodes']), 1e-6, None)
    weight_sum = weights.sum(axis=1)
    # detected hosts: their own period; its density relative to the field distribution is w(P_obs) / mean of w over the nodes
    period_factor = (1.0 / jnp.clip(p_detect_isotropic(data['p_obs'][:, None])[:, 0], 1e-6, None)) / (weight_sum / weights.shape[1])
    mean_detected = (mean0 + c_p * data['p_obs'])[:, None] + args.beta * log_sin_star
    density = active * period_factor * (jax_norm.pdf((data['log_amp'][:, None] - mean_detected) / s) / s).mean(axis=1)
    # undetected hosts: inactive, or active and below the threshold, marginalised over period (node k pairs a period with an orientation)
    mean_nodes = mean0[:, None] + c_p * data['p_nodes'] + args.beta * log_sin_star
    below = (weights * ndtr((threshold - mean_nodes) / s)).sum(axis=1) / weight_sum
    missed = (1.0 - active) + active * below
    likelihood = jnp.where(data['detected'], density, missed)
    numpyro.factor('likelihood', jnp.sum(jnp.log(likelihood + 1e-300)))


start = time.time()
mcmc = MCMC(NUTS(model, target_accept_prob=0.9), num_warmup=args.warmup, num_samples=args.draws, num_chains=args.chains,
            chain_method='parallel', progress_bar=False)
mcmc.run(jax.random.PRNGKey(3), data)
samples = {k: np.asarray(v) for k, v in mcmc.get_samples().items()}
summary = numpyro.diagnostics.summary(mcmc.get_samples(group_by_chain=True))
r_hat = max(float(summary[k]['r_hat']) for k in summary)
pick = np.random.default_rng(0).choice(len(samples['scale']), args.keep, replace=False)
out = {'group': args.group, 'beta': args.beta, 'period': not args.no_period, 'n_hosts': int(len(hosts)), 'n_detected': int(detected.sum()), 'max_r_hat': r_hat,
       'median': {k: float(np.median(v)) for k, v in samples.items()}, 'sd': {k: float(np.std(v)) for k, v in samples.items()},
       'draws': {k: [float(x) for x in v[pick]] for k, v in samples.items()}}
folder = DATA / 'selection' / 'draws'
folder.mkdir(exist_ok=True)
path = folder / ('nuisance_%s_beta%.2f%s.json' % (args.group, args.beta, '_noperiod' if args.no_period else ''))
path.write_text(json.dumps(out))
print('%s beta %.2f: %d hosts, %d detected | max r_hat %.3f | c_P %s | s = %.3f +/- %.3f dex | scale %.1f deg | %.0f s -> %s' % (
    args.group, args.beta, len(hosts), detected.sum(), r_hat, 'off' if args.no_period else '%.2f +/- %.2f' % (out['median']['cP'], out['sd']['cP']), np.exp(out['median']['log_s']), np.exp(out['median']['log_s']) * out['sd']['log_s'],
    out['median']['scale'], time.time() - start, path.name), flush=True)
