"""Joint posterior of the amplitude exponent beta and the obliquity dispersion sigma (Appendix D).

For each beta on a grid, the selection model is refitted (selection_model/fit_selection.py) and the slopes are simulated with
the selection parameters drawn from their posterior (12_simulate_slopes.py --nuisance draws --tag marg), so the likelihood of
the observed slope is marginalised over the selection parameters.  The likelihood is a kernel density of the simulated slopes,
interpolated in sigma and in beta.  Priors: Fabrycky & Winn (2009) for sigma, uniform for beta.
Writes outputs/joint_beta_sigma.json and outputs/fig_beta_sigma.pdf.  Run from the top-level directory:  python code/20_joint_beta_sigma.py"""
import json

import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from scipy.stats import gaussian_kde

from common import GROUP_NAMES, OUT, save_json

BETAS = [0.3, 0.4, 0.5, 0.6, 0.65, 0.7, 0.8, 0.9, 1.0, 1.1, 1.2]
BETA_FINE = np.linspace(0.3, 1.2, 181)
SIGMA_FINE = np.linspace(0.05, 180, 3600)
KAPPA = 1.0 / np.deg2rad(SIGMA_FINE) ** 2
PRIOR_SIGMA = (1 + KAPPA ** 2) ** -0.75 * 2.0 / np.deg2rad(SIGMA_FINE) ** 3
BETA_PRIORS = {'0.3-1.2': (0.3, 1.2), '0.5-1.0': (0.5, 1.0)}


def likelihood_surface(group):
    """KDE likelihood of the observed slope on the fine (beta, sigma) grid (Appendix D).

    Parameters
    ----------
    group : str
        Sample name, e.g. 'giant_planets' or 'q_below_0.1' (reads slopes_<group>_beta<beta>_marg.json).

    Returns
    -------
    ndarray, shape (len(BETA_FINE), len(SIGMA_FINE))
        Likelihood (unnormalised), linearly interpolated in sigma (deg) and then in beta.
    """
    rows = []
    for beta in BETAS:
        d = json.loads((OUT / 'sims' / ('slopes_%s_beta%.2f_marg.json' % (group, beta))).read_text())
        keys = sorted([k for k in d['sims'] if k != 'iso'], key=float)
        sigma = np.array([float(k) for k in keys])
        like = np.array([gaussian_kde(np.asarray(d['sims'][k]))(d['observed'])[0] for k in keys])
        rows.append(np.interp(SIGMA_FINE, sigma, like))
    rows = np.array(rows)                                                  # (n_beta, n_sigma_fine)
    surface = np.array([np.interp(BETA_FINE, BETAS, rows[:, j]) for j in range(rows.shape[1])]).T
    return surface                                                         # (n_beta_fine, n_sigma_fine)


def quantiles(grid, density, probabilities):
    """Quantiles of a gridded one-dimensional density.

    Parameters
    ----------
    grid : ndarray, shape (n,)
        Grid values (sigma in deg or beta).
    density : ndarray, shape (n,)
        Unnormalised density on grid.
    probabilities : sequence of float
        Cumulative probabilities in (0, 1].

    Returns
    -------
    list of float
        First grid value whose normalised cumulative sum reaches each probability.
    """
    cdf = np.cumsum(density)
    cdf = cdf / cdf[-1]
    return [float(grid[np.argmax(cdf >= p)]) for p in probabilities]


def highest_density_level(density, mass):
    """Density level enclosing a given probability mass, for highest-density contours.

    Parameters
    ----------
    density : ndarray, any shape
        Unnormalised density on a grid (here (n_beta_fine, n_sigma_fine)).
    mass : float
        Enclosed probability, e.g. 0.68 or 0.95.

    Returns
    -------
    float
        Level such that grid cells above it hold the fraction mass of the total.
    """
    flat = np.sort(density.ravel())[::-1]
    cumulative = np.cumsum(flat) / flat.sum()
    return float(flat[np.argmax(cumulative >= mass)])


results = {}
surfaces = {}
for group in ('giant_planets', 'q_below_0.1'):
    like = likelihood_surface(group)
    joint = like * PRIOR_SIGMA[None, :]
    surfaces[group] = joint
    out = {}
    for name, (low, high) in BETA_PRIORS.items():
        inside = (BETA_FINE >= low - 1e-9) & (BETA_FINE <= high + 1e-9)
        sigma_post = joint[inside].sum(axis=0)
        beta_post = joint[inside].sum(axis=1)
        lo, med, hi, up = quantiles(SIGMA_FINE, sigma_post, (0.16, 0.5, 0.84, 0.95))
        b_lo95, b_lo, b_med, b_hi = quantiles(BETA_FINE[inside], beta_post, (0.05, 0.16, 0.5, 0.84))
        out['beta_prior_' + name] = {'sigma_median': med, 'sigma_lo68': lo, 'sigma_hi68': hi, 'sigma_up95': up,
                                     'beta_median': b_med, 'beta_lo68': b_lo, 'beta_hi68': b_hi, 'beta_lower95': b_lo95}
    for beta in (0.4, 0.65, 0.8, 1.0, 1.2):
        row = joint[np.argmin(np.abs(BETA_FINE - beta))]
        lo, med, hi, up = quantiles(SIGMA_FINE, row, (0.16, 0.5, 0.84, 0.95))
        out['fixed_beta_%.2f' % beta] = {'sigma_median': med, 'sigma_lo68': lo, 'sigma_hi68': hi, 'sigma_up95': up}
    # sigma quantiles at fixed beta on a fine beta grid, for the curve in Figure B1 (middle panel)
    curve = {'beta': [], 'sigma_median': [], 'sigma_lo68': [], 'sigma_hi68': []}
    for beta in np.round(np.arange(0.4, 1.2001, 0.01), 2):
        lo, med, hi = quantiles(SIGMA_FINE, joint[np.argmin(np.abs(BETA_FINE - beta))], (0.16, 0.5, 0.84))
        curve['beta'].append(float(beta))
        curve['sigma_median'].append(med)
        curve['sigma_lo68'].append(lo)
        curve['sigma_hi68'].append(hi)
    out['fixed_beta_curve'] = curve
    # largest likelihood over sigma at each beta, relative to the overall maximum: where even perfect alignment cannot give the slope
    profile = like.max(axis=1) / like.max()
    out['beta_profile'] = {'beta': [float(b) for b in BETA_FINE[::20]], 'relative_max_likelihood': [float(v) for v in profile[::20]]}
    results[group] = out
    a, f1, f65 = out['beta_prior_0.3-1.2'], out['fixed_beta_1.00'], out['fixed_beta_0.65']
    print('%-14s beta free (0.3-1.2): sigma %.1f (68%% %.1f-%.1f), 95%% < %.1f | beta %.2f (68%% %.2f-%.2f), 95%% > %.2f' % (
        group, a['sigma_median'], a['sigma_lo68'], a['sigma_hi68'], a['sigma_up95'], a['beta_median'], a['beta_lo68'], a['beta_hi68'], a['beta_lower95']))
    b = out['beta_prior_0.5-1.0']
    print('%-14s beta free (0.5-1.0): sigma %.1f (68%% %.1f-%.1f), 95%% < %.1f' % ('', b['sigma_median'], b['sigma_lo68'], b['sigma_hi68'], b['sigma_up95']))
    print('%-14s selection parameters marginalised, beta = 1: sigma %.1f (68%% %.1f-%.1f), 95%% < %.1f | beta = 0.65: %.1f (%.1f-%.1f), 95%% < %.1f' % (
        '', f1['sigma_median'], f1['sigma_lo68'], f1['sigma_hi68'], f1['sigma_up95'], f65['sigma_median'], f65['sigma_lo68'], f65['sigma_hi68'], f65['sigma_up95']))
save_json('joint_beta_sigma.json', results)

plt.rcParams.update({'font.size': 13, 'font.family': 'serif', 'mathtext.fontset': 'cm', 'xtick.direction': 'in', 'ytick.direction': 'in'})
fig, axes = plt.subplots(1, 2, figsize=(10, 4.2), sharey=True)
show = SIGMA_FINE <= 70
for ax, group in zip(axes, ('giant_planets', 'q_below_0.1')):
    joint = surfaces[group]
    levels = [highest_density_level(joint, 0.95), highest_density_level(joint, 0.68)]
    ax.contourf(SIGMA_FINE[show], BETA_FINE, joint[:, show], levels=[levels[0], levels[1], joint.max()], colors=['#c6dbef', '#6baed6'])
    ax.contour(SIGMA_FINE[show], BETA_FINE, joint[:, show], levels=levels, colors='k', linewidths=1.0)
    for beta in (1.0, 0.65):
        ax.axhline(beta, color='0.3', lw=0.8, ls=':')
    ax.set_xlabel(r'Obliquity dispersion $\sigma$ (deg)')
    ax.set_title(GROUP_NAMES[group], fontsize=13)
axes[0].set_ylabel(r'Amplitude exponent $\beta$')
fig.tight_layout()
fig.savefig(OUT / 'fig_beta_sigma.pdf', bbox_inches='tight')
fig.savefig(OUT / 'fig_beta_sigma.png', dpi=150, bbox_inches='tight')
print('written outputs/joint_beta_sigma.json and outputs/fig_beta_sigma.pdf')
