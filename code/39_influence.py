"""Appendix B.1: influence diagnostics of the slopes (not an alternative analysis).
For each group: least-squares slope, Spearman rank correlation of the amplitude residual with log10 sin i, the range of the
leave-one-out Theil-Sen slopes, and the least-squares slope after removing the 1, 2, 3 and 5 hosts that individually change
it most. Writes outputs/influence.json.  Run from the top-level directory:  python code/39_influence.py"""
import numpy as np
from scipy.stats import spearmanr

from common import amplitude_hosts, groups, save_json, theil_sen

G = groups()
out = {}
for name in ('giant_planets', 'brown_dwarfs', 'q_below_0.1', 'stellar_companions'):
    d = amplitude_hosts(G[name])
    x, y = d.log_sin_i.values, d.amp_resid.values
    ols = float(np.polyfit(x, y, 1)[0])
    leave_one_out_ts = np.array([theil_sen(np.delete(x, j), np.delete(y, j)) for j in range(len(x))])
    leave_one_out_ols = np.array([np.polyfit(np.delete(x, j), np.delete(y, j), 1)[0] for j in range(len(x))])
    order = np.argsort(-np.abs(leave_one_out_ols - ols))             # most influential on the least-squares slope first
    removed = {}
    for k in (1, 2, 3, 5):
        keep = np.setdiff1d(np.arange(len(x)), order[:k])
        removed[str(k)] = float(np.polyfit(x[keep], y[keep], 1)[0])
    out[name] = {'n': int(len(x)), 'theil_sen': float(theil_sen(x, y)), 'least_squares': ols, 'spearman': float(spearmanr(x, y)[0]),
                 'leave_one_out_theil_sen': [float(leave_one_out_ts.min()), float(leave_one_out_ts.max())],
                 'least_squares_without_most_influential': removed}
    print('%-18s N %3d | Theil-Sen %.2f, least squares %.2f, Spearman %+.2f | leave-one-out Theil-Sen %.2f-%.2f | '
          'least squares without the 1/2/3/5 most influential hosts: %s' % (
              name, len(x), out[name]['theil_sen'], ols, out[name]['spearman'], leave_one_out_ts.min(), leave_one_out_ts.max(),
              ' / '.join('%.2f' % v for v in removed.values())))
save_json('influence.json', out)
print('written outputs/influence.json')
