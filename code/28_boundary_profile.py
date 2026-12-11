"""Where does the amplitude slope change with mass ratio? (Section 4.3, and its use in Section 5.3)

The amplitude residual of the hosts of the amplitude test is modelled as
    amp_resid = a0 + a1 S + log10(sin i) (b0 + b1 S),
where S is a smooth step in log10 q at the transition mass ratio q_t with width w. For each q_t on a grid the width is
optimised over a small grid, and the gain in log likelihood (Gaussian residuals) from the change of slope b1 is recorded:
a profile likelihood of q_t. The profile shows two local maxima; each is described by a Gaussian in log10 q, fitted
together with a quadratic baseline, whose centre and width give the quoted q_t and its range.
Writes outputs/boundary_profile.json.  Run from the top-level directory:  python code/28_boundary_profile.py"""
import numpy as np
import pandas as pd
from scipy.optimize import curve_fit

from common import amplitude_hosts, groups, save_json

Q_GRID = np.logspace(np.log10(0.004), np.log10(0.20), 80)
WIDTH_GRID = np.array([0.01, 0.02, 0.04, 0.07, 0.10, 0.15, 0.25])     # dex
X0 = -1.5        # centre of the baseline polynomial in log10 q


def step(log_q, q_t, width):
    return 1.0 / (1.0 + np.exp(-(log_q - np.log10(q_t)) / width))


def gaussian_loglike(y, design):
    coefficients = np.linalg.lstsq(design, y, rcond=None)[0]
    residuals = y - design @ coefficients
    return -0.5 * len(y) * np.log(np.sum(residuals ** 2) / len(y))


def slope_change_gain(hosts):
    """Profile of the log-likelihood gain of a change of slope at q_t (best width at each q_t)."""
    y = hosts.amp_resid.values
    log_q = np.log10(hosts.q.values)
    x = hosts.log_sin_i.values
    one = np.ones(len(hosts))
    gains = np.empty(len(Q_GRID))
    for k, q_t in enumerate(Q_GRID):
        best = -np.inf
        for width in WIDTH_GRID:
            s = step(log_q, q_t, width)
            without_change = gaussian_loglike(y, np.c_[one, s, x])
            with_change = gaussian_loglike(y, np.c_[one, s, x, x * s])
            best = max(best, with_change - without_change)
        gains[k] = best
    return gains


def two_peaks(log_q, profile):
    """Two Gaussians in log10 q on a quadratic baseline."""
    def model(x, c, b, d, a1, m1, w1, a2, m2, w2):
        u = x - X0
        return c + b * u + d * u ** 2 + a1 * np.exp(-0.5 * ((x - m1) / w1) ** 2) + a2 * np.exp(-0.5 * ((x - m2) / w2) ** 2)
    start = [-1.15, 0.0, 0.0, 0.45, np.log10(0.0186), 0.06, 1.2, np.log10(0.0906), 0.06]
    lower = [-3, -5, -10, 0, np.log10(0.008), 0.005, 0, np.log10(0.04), 0.005]
    upper = [1, 5, 10, 3, np.log10(0.035), 0.5, 3, np.log10(0.2), 0.5]
    params = curve_fit(model, log_q, profile, p0=start, bounds=(lower, upper))[0]
    rms = float(np.std(profile - model(log_q, *params)))
    peaks = {}
    for name, (height, centre, width) in (('lower', params[3:6]), ('upper', params[6:9])):
        peaks[name] = {'q_t': float(10 ** centre), 'q_low': float(10 ** (centre - width)), 'q_high': float(10 ** (centre + width)),
                       'width_dex': float(width), 'height': float(height)}
    return peaks, rms


G = groups()
hosts = pd.concat([amplitude_hosts(G[k]) for k in ('giant_planets', 'brown_dwarfs', 'stellar_companions')], ignore_index=True)
gains = slope_change_gain(hosts)
relative = gains - gains.max()
peaks, rms = two_peaks(np.log10(Q_GRID), relative)
results = {'N': int(len(hosts)), 'max_gain': float(gains.max()), 'q_grid': Q_GRID.tolist(), 'profile': gains.tolist(), 'peaks': peaks, 'fit_rms': rms}
print('%d hosts | largest gain of a change of slope %.2f in ln L' % (len(hosts), gains.max()))
for name, p in peaks.items():
    print('%-5s peak q_t = %.4f (+%.4f/-%.4f) | height above the baseline %.2f' % (name, p['q_t'], p['q_high'] - p['q_t'], p['q_t'] - p['q_low'], p['height']))
print('rms of the fit %.2f' % rms)
save_json('boundary_profile.json', results)
print('written outputs/boundary_profile.json')
