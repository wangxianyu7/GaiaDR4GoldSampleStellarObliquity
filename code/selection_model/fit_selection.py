"""Fit of the selection model of the slope simulations, for a given amplitude exponent beta, on the same hosts as the
amplitude test (both quality rules applied).  Saves posterior draws of the selection parameters so that the simulations can
marginalise over them (Appendix C).

Model: an active host has log amplitude
    y = g . z + beta log10 sin i_star + s eps,
z = (1, T - 12, (Teff - 4700)/500) (common.selection_covariates), activity probability logistic in the
standardised tangential velocity, detection when y exceeds the magnitude-dependent threshold; obliquities follow a Fisher
distribution whose dispersion is fitted with the prior of Fabrycky & Winn (2009).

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
from common import DATA, PROT_MIN, groups, kept_if_detected, selection_covariates

parser = argparse.ArgumentParser()
parser.add_argument('--group', required=True, choices=['giant_planets', 'brown_dwarfs', 'stellar_companions'])
parser.add_argument('--beta', type=float, default=1.0)
parser.add_argument('--warmup', type=int, default=1000)
parser.add_argument('--draws', type=int, default=2000)
parser.add_argument('--chains', type=int, default=4)
parser.add_argument('--keep', type=int, default=500, help='number of thinned posterior draws to save')
parser.add_argument('--nodes', type=int, default=80, help='integration nodes per host')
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
data = {'uniform': jnp.array(rng.random(shape)), 'cos_azimuth': jnp.array(np.cos(2 * np.pi * rng.random(shape))),
        'cos_i': jnp.array(np.cos(inclination)), 'sin_i': jnp.array(np.sin(inclination)), 'covariates': jnp.array(covariates),
        'velocity': jnp.array(velocity), 'log_amp': jnp.array(log_amp),
        'threshold': jnp.array(level), 'detected': jnp.array(detected)}


def model(data):
    scale = numpyro.sample('scale', dist.Uniform(0.01, 180.0))                   # dispersion in degrees
    scale_rad = jnp.deg2rad(scale)
    numpyro.factor('prior_kappa', -0.75 * jnp.log1p(scale_rad ** -4) - 3 * jnp.log(scale_rad))
    g = jnp.stack([numpyro.sample('g%d' % k, dist.Uniform(*BOUNDS['g%d' % k])) for k in range(N_COVARIATES)])
    log_s = numpyro.sample('log_s', dist.Uniform(*BOUNDS['log_s']))
    a0 = numpyro.sample('a0', dist.Uniform(*BOUNDS['a0']))
    a1 = numpyro.sample('a1', dist.Uniform(*BOUNDS['a1']))
    kappa = 1.0 / scale_rad ** 2
    u = data['uniform']
    cos_psi = jnp.clip(1.0 + jnp.log(u + (1.0 - u) * jnp.exp(-2.0 * kappa)) / kappa, -1.0, 1.0)
    sin_psi = jnp.sqrt(jnp.clip(1.0 - cos_psi ** 2, 0.0, 1.0))
    cos_star = cos_psi * data['cos_i'] + sin_psi * data['sin_i'] * data['cos_azimuth']
    log_sin_star = jnp.log10(jnp.clip(jnp.sqrt(jnp.clip(1.0 - cos_star ** 2, 0.0, 1.0)), 1e-3, 1.0))
    mean = (data['covariates'] @ g)[:, None] + args.beta * log_sin_star
    s = jnp.exp(log_s)
    active = expit(a0 + a1 * data['velocity'])[:, None]
    density = active * jax_norm.pdf((data['log_amp'][:, None] - mean) / s) / s
    missed = (1.0 - active) + active * ndtr((data['threshold'][:, None] - mean) / s)
    likelihood = jnp.where(data['detected'][:, None], density, missed).mean(axis=1)
    numpyro.factor('likelihood', jnp.sum(jnp.log(likelihood + 1e-300)))


start = time.time()
mcmc = MCMC(NUTS(model, target_accept_prob=0.9), num_warmup=args.warmup, num_samples=args.draws, num_chains=args.chains,
            chain_method='parallel', progress_bar=False)
mcmc.run(jax.random.PRNGKey(3), data)
samples = {k: np.asarray(v) for k, v in mcmc.get_samples().items()}
summary = numpyro.diagnostics.summary(mcmc.get_samples(group_by_chain=True))
r_hat = max(float(summary[k]['r_hat']) for k in summary)
pick = np.random.default_rng(0).choice(len(samples['scale']), args.keep, replace=False)
out = {'group': args.group, 'beta': args.beta, 'n_hosts': int(len(hosts)), 'n_detected': int(detected.sum()), 'max_r_hat': r_hat,
       'median': {k: float(np.median(v)) for k, v in samples.items()}, 'sd': {k: float(np.std(v)) for k, v in samples.items()},
       'draws': {k: [float(x) for x in v[pick]] for k, v in samples.items()}}
folder = DATA / 'selection' / 'draws'
folder.mkdir(exist_ok=True)
path = folder / ('nuisance_%s_beta%.2f.json' % (args.group, args.beta))
path.write_text(json.dumps(out))
print('%s beta %.2f: %d hosts, %d detected | max r_hat %.3f | s = %.3f +/- %.3f dex | scale %.1f deg | %.0f s -> %s' % (
    args.group, args.beta, len(hosts), detected.sum(), r_hat, np.exp(out['median']['log_s']), np.exp(out['median']['log_s']) * out['sd']['log_s'],
    out['median']['scale'], time.time() - start, path.name), flush=True)
