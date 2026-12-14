"""Does the inclination trend depend on the field reference?  (Section 4.2, Table 2, Appendix D)

The amplitude residual is the host's log amplitude minus a reference from matched field stars, so its slope on log sin i is
the slope of the raw log amplitude minus the slope of the reference.  This script reports that decomposition, and repeats the
test without field stars: effective temperature, log rotation period and TESS magnitude are regressed out of both log sin i
and the raw log amplitude within each host sample (linear, and with squares and cross terms), and the residualised
inclinations are permuted within the orbit-significance strata.
Also: correlations of the orbital inclination with host properties, the hosts with a TESS contamination ratio below 0.1, a check of whether the selection model reproduces the
inclination correlations of the detected hosts, and the permutation test without the orbit-significance strata.
Writes outputs/adjustment.json.  Run from the top-level directory:  python code/19_adjustment_check.py"""
import numpy as np
from scipy.stats import spearmanr

from common import amplitude_hosts, groups, load_sample, permutation_test, save_json, strata_of, theil_sen

N_PERM = 1_000_000
N_UNSTRATIFIED = 1_000_000      # also used for the low-contamination subset, whose significance exceeds the resolution of 1e5
G = groups(load_sample())
results = {}


def partial_out(v, Z):
    """Residual of v after a least-squares fit on an intercept and the columns of Z.

    Parameters
    ----------
    v : ndarray, shape (n,)
        Variable to residualise, e.g. log10 sin i or log10 amplitude.
    Z : ndarray, shape (n, k)
        Standardised host covariates (Teff, log P, T mag, and optionally squares and cross terms).

    Returns
    -------
    ndarray, shape (n,)
        v minus its fitted value, in the units of v.
    """
    design = np.column_stack([np.ones(len(v)), Z])
    return v - design @ np.linalg.lstsq(design, v, rcond=None)[0]


def standardise(v):
    """Subtract the mean and divide by the standard deviation.

    Parameters
    ----------
    v : ndarray, shape (n,)
        Host property in any units.

    Returns
    -------
    ndarray, shape (n,)
        Dimensionless standardised values.
    """
    return (v - v.mean()) / v.std()


for k, key in enumerate(('giant_planets', 'brown_dwarfs', 'q_below_0.1', 'stellar_companions')):
    d = amplitude_hosts(G[key])
    x = d.log_sin_i.values
    raw = np.log10(d.amp_pct.values)
    resid = d.amp_resid.values
    reference = raw - resid
    teff = standardise(d.tars_teff.values)
    logp = standardise(np.log10(d.prot.values))
    tmag = standardise(d.tars_Tmag.values)
    linear = np.column_stack([teff, logp, tmag])
    quadratic = np.column_stack([teff, logp, tmag, teff ** 2, logp ** 2, tmag ** 2, teff * logp, teff * tmag, logp * tmag])
    strata = strata_of(d.significance.values)
    out = {'N_amp': int(len(d)), 'slope_raw': theil_sen(x, raw), 'slope_reference': theil_sen(x, reference), 'slope_residual': theil_sen(x, resid)}
    cases = (('raw', x, raw), ('hosts_linear', partial_out(x, linear), partial_out(raw, linear)),
             ('hosts_quadratic', partial_out(x, quadratic), partial_out(raw, quadratic)))
    for j, (label, xx, yy) in enumerate(cases):
        out[label] = permutation_test(xx, yy, strata, n_perm=N_PERM, seed=190 + 10 * k + j)
    results[key] = out
    print('%-18s N %3d | slopes raw %.2f, reference %.2f, residual %.2f | raw %.2f sigma | hosts-only linear %.2f +/- %.2f (%.2f sigma), quadratic %.2f +/- %.2f (%.2f sigma)' % (
        key, len(d), out['slope_raw'], out['slope_reference'], out['slope_residual'], out['raw']['sigma'],
        out['hosts_linear']['slope'], out['hosts_linear']['perm_sd'], out['hosts_linear']['sigma'],
        out['hosts_quadratic']['slope'], out['hosts_quadratic']['perm_sd'], out['hosts_quadratic']['sigma']), flush=True)

print('\n== Spearman correlation of log sin i with host properties (TARS table 4 values, available for every searched host)')
corr = {}
for key in ('giant_planets', 'brown_dwarfs', 'stellar_companions'):
    searched = G[key]
    undetected = searched[searched.rot_detected != 1]
    detected = amplitude_hosts(searched)
    c = {}
    for label, sub in (('searched', searched), ('undetected', undetected), ('detected', detected)):
        c[label + '_teff'] = float(spearmanr(sub.log_sin_i, sub.t4_teff)[0])
        c[label + '_tmag'] = float(spearmanr(sub.log_sin_i, sub.t4_Tmag)[0])
    c['detected_logp'] = float(spearmanr(detected.log_sin_i, np.log10(detected.prot))[0])
    corr[key] = c
    print('%-18s Teff: searched %+.2f, undetected %+.2f, amplitude test %+.2f | T mag: searched %+.2f, undetected %+.2f, amplitude test %+.2f | log P (amplitude test) %+.2f' % (
        key, c['searched_teff'], c['undetected_teff'], c['detected_teff'], c['searched_tmag'], c['undetected_tmag'], c['detected_tmag'], c['detected_logp']))
results['correlations'] = corr

print('\n== Hosts with a TESS contamination ratio below 0.1 (hosts without a ratio are kept, as in quality rule 2)')
for k, key in enumerate(('giant_planets', 'brown_dwarfs', 'q_below_0.1', 'stellar_companions')):
    d = amplitude_hosts(G[key])
    is_clean = (d.tess_contamratio.fillna(0) < 0.1).values
    clean = d[is_clean].reset_index(drop=True)
    r = permutation_test(clean.log_sin_i.values, clean.amp_resid.values, strata_of(clean.significance.values), n_perm=N_UNSTRATIFIED, seed=390 + k)
    r.update(N_amp=int(len(clean)), N_all=int(len(d)))
    results['contam_below_0.1_' + key] = r
    print('%-18s below 0.1: %3d of %3d hosts, slope %.2f +/- %.2f, k %d of %d, %.2f sigma' % (
        key, len(clean), len(d), r['slope'], r['perm_sd'], r['k'], r['B'], r['sigma']), flush=True)

print('\n== Does the selection model reproduce the inclination correlations of the detected giant-planet hosts?')
import json
from pathlib import Path
from common import DATA, PROT_MIN, LOG_P_CENTRE, kept_if_detected, quality_bad, selection_covariates, selection_medians, twin_log_periods, period_weights
THRESHOLD = json.loads(Path(DATA / 'selection' / 'detection_threshold.json').read_text())['2.5']
h = G['giant_planets']
h = h[~quality_bad(h)].reset_index(drop=True)
nu = selection_medians('giant_planets', 1.0)
fit = h[kept_if_detected(h) & ~((h.rot_detected == 1) & (h.prot < PROT_MIN))]      # the hosts of the selection fit, which standardises v_tan the same way
covariates = selection_covariates(h)
velocity = np.nan_to_num((h.vtan.values - np.nanmean(fit.vtan.values)) / np.nanstd(fit.vtan.values))
mean0 = covariates @ np.array([nu['g%d' % j] for j in range(covariates.shape[1])])
scatter = np.exp(nu['log_s'])
p_active = 1.0 / (1.0 + np.exp(-(nu['a0'] + nu['a1'] * velocity)))
level = np.interp(h.t4_Tmag.values, THRESHOLD['tmag'], THRESHOLD['log_amp'])
c_p = nu.get('cP', 0.0)
twins = twin_log_periods(h)
period_cdf = np.cumsum(period_weights(mean0, c_p, scatter, 1.0, level, twins), axis=1)
rng = np.random.default_rng(19)
n_hosts = len(h)
predictive = {}
observed_hosts = amplitude_hosts(G['giant_planets'])
observed = (float(spearmanr(observed_hosts.log_sin_i, observed_hosts.t4_Tmag)[0]), float(spearmanr(observed_hosts.log_sin_i, observed_hosts.t4_teff)[0]),
            float(spearmanr(observed_hosts.log_sin_i, np.log10(observed_hosts.prot))[0]))
kept = kept_if_detected(h).values
edge_on = np.degrees(np.arcsin(10 ** h.log_sin_i.values)) >= 60
in_test = kept & ~((h.rot_detected == 1) & (h.prot < PROT_MIN)).values
observed_detected = (h.rot_detected.values == 1) & (h.prot.values >= PROT_MIN)
observed_fraction = (float(observed_detected[in_test & edge_on].mean()), float(observed_detected[in_test & ~edge_on].mean()))
for label in ('aligned', 'isotropic'):
    rho_t = []
    rho_teff = []
    rho_p = []
    fractions = []
    for _ in range(5000):
        i_true = np.deg2rad(h.inclination.values + h.inclination_error.fillna(0).values * rng.normal(size=n_hosts))
        cos_psi = np.ones(n_hosts) if label == 'aligned' else rng.uniform(-1, 1, n_hosts)
        cos_star = cos_psi * np.cos(i_true) + np.sqrt(1 - cos_psi ** 2) * np.sin(i_true) * np.cos(2 * np.pi * rng.random(n_hosts))
        log_sin_star = np.log10(np.clip(np.sqrt(np.clip(1 - cos_star ** 2, 0, 1)), 1e-3, 1))
        node = np.minimum((period_cdf < rng.random((n_hosts, 1)) * period_cdf[:, -1:]).sum(axis=1), period_cdf.shape[1] - 1)
        log_p = twins[np.arange(n_hosts), node]
        found = (rng.random(n_hosts) < p_active) & (mean0 + c_p * (log_p - LOG_P_CENTRE) + log_sin_star + scatter * rng.normal(size=n_hosts) > level) & kept
        rho_t.append(spearmanr(h.log_sin_i.values[found], h.t4_Tmag.values[found])[0])
        rho_teff.append(spearmanr(h.log_sin_i.values[found], h.t4_teff.values[found])[0])
        rho_p.append(spearmanr(h.log_sin_i.values[found], log_p[found])[0])
        fractions.append((found[in_test & edge_on].mean(), found[in_test & ~edge_on].mean()))
    rho_t = np.array(rho_t)
    rho_teff = np.array(rho_teff)
    rho_p = np.array(rho_p)
    fractions = np.array(fractions)
    predictive[label] = {'rho_tmag_mean': float(rho_t.mean()), 'rho_tmag_sd': float(rho_t.std()), 'p_tmag': float(np.mean(rho_t >= observed[0])),
                         'p_joint': float(np.mean((rho_t >= observed[0]) & (rho_teff <= observed[1]))),
                         'rho_teff_mean': float(rho_teff.mean()), 'rho_teff_sd': float(rho_teff.std()), 'p_teff': float(np.mean(rho_teff <= observed[1])),
                         'rho_logp_mean': float(rho_p.mean()), 'p_logp': float(np.mean(np.abs(rho_p) >= abs(observed[2]))),
                         'fraction_edge_on': float(fractions[:, 0].mean()), 'fraction_face_on': float(fractions[:, 1].mean()),
                         'observed_fraction_edge_on': observed_fraction[0], 'observed_fraction_face_on': observed_fraction[1]}
    q = predictive[label]
    print('%-9s model: rho(log sin i, T mag) %+.2f +/- %.2f (observed %+.2f, fraction of simulations as extreme %.3f) | Teff %+.2f +/- %.2f (observed %+.2f, %.3f)' % (
        label, q['rho_tmag_mean'], q['rho_tmag_sd'], observed[0], q['p_tmag'], q['rho_teff_mean'], q['rho_teff_sd'], observed[1], q['p_teff']))
    print('          log P %+.2f (observed %+.2f, |sim| >= |obs| %.3f) | detected fraction i >= 60: %.3f, below: %.3f (observed %.3f, %.3f)' % (
        q['rho_logp_mean'], observed[2], q['p_logp'], q['fraction_edge_on'], q['fraction_face_on'], *observed_fraction))
results['predictive_check'] = predictive

print('\n== Other treatments, all four samples (Table 2)')
import pandas as pd
for k, key in enumerate(('giant_planets', 'brown_dwarfs', 'q_below_0.1', 'stellar_companions')):
    d = amplitude_hosts(G[key])
    x = d.log_sin_i.values
    raw = np.log10(d.amp_pct.values)
    resid = d.amp_resid.values
    # permutation within octiles of TESS magnitude instead of the significance bins
    r = permutation_test(x, resid, np.asarray(pd.qcut(d.t4_Tmag, 8, labels=False, duplicates='drop')), n_perm=N_PERM, seed=590 + k)
    results['tmag_strata_' + key] = r
    # without the hosts brighter than T = 10
    faint = d[d.t4_Tmag >= 10].reset_index(drop=True)
    f = permutation_test(faint.log_sin_i.values, faint.amp_resid.values, strata_of(faint.significance.values), n_perm=N_PERM, seed=690 + k)
    f.update(N_amp=int(len(faint)))
    results['no_bright_' + key] = f
    # hosts-only adjustment (linear) without the significance bins
    linear = np.column_stack([standardise(d.tars_teff.values), standardise(np.log10(d.prot.values)), standardise(d.tars_Tmag.values)])
    u = permutation_test(partial_out(x, linear), partial_out(raw, linear), np.zeros(len(d), dtype=int), n_perm=N_PERM, seed=790 + k)
    results['hosts_linear_unstratified_' + key] = u
    print('%-18s T-mag strata %.2f +/- %.2f (%.2f sigma) | T >= 10 (%d hosts) %.2f +/- %.2f (%.2f sigma) | hosts-only linear, no strata %.2f +/- %.2f (%.2f sigma)' % (
        key, r['slope'], r['perm_sd'], r['sigma'], len(faint), f['slope'], f['perm_sd'], f['sigma'], u['slope'], u['perm_sd'], u['sigma']), flush=True)

print('\n== Which hosts carry the trend (Section 4.1): hosts below and above 45 deg, and leave-one-out slopes')
rng_extra = np.random.default_rng(2026)
all_amp = pd.concat([amplitude_hosts(G[k]) for k in ('giant_planets', 'brown_dwarfs', 'stellar_companions')]).reset_index(drop=True)
for k, key in ((0, 'giant_planets'), (2, 'q_below_0.1')):
    d = amplitude_hosts(G[key])
    x = d.log_sin_i.values
    y = d.amp_resid.values
    low = d.inc_folded.values < 45
    high = d[~low].reset_index(drop=True)
    r_high = permutation_test(high.log_sin_i.values, high.amp_resid.values, strata_of(high.significance.values), n_perm=N_PERM, seed=890 + k)
    leave_one_out = [theil_sen(np.delete(x, j), np.delete(y, j)) for j in range(len(d))]
    results['lever_' + key] = {'n_low': int(low.sum()), 'n_high': int((~low).sum()), 'mean_resid_low': float(y[low].mean()), 'mean_resid_high': float(y[~low].mean()),
                               'high_only': r_high, 'loo_min': float(min(leave_one_out)), 'loo_max': float(max(leave_one_out))}
    print('%-18s i < 45 deg: %2d hosts, mean residual %+.3f | i >= 45: %3d hosts, mean %+.3f, slope %.2f +/- %.2f (%.2f sigma) | leave-one-out slope %.3f-%.3f' % (
        key, low.sum(), y[low].mean(), (~low).sum(), y[~low].mean(), r_high['slope'], r_high['perm_sd'], r_high['sigma'], min(leave_one_out), max(leave_one_out)), flush=True)

print('\n== Slope below q = 0.1 minus slope above it (Section 4.3), with a permutation of the group labels')
is_substellar = (all_amp.q < 0.1).values
xa = all_amp.log_sin_i.values
ya = all_amp.amp_resid.values
observed_difference = theil_sen(xa[is_substellar], ya[is_substellar]) - theil_sen(xa[~is_substellar], ya[~is_substellar])
null_difference = []
for _ in range(1_000_000):
    label = rng_extra.permutation(is_substellar)
    null_difference.append(theil_sen(xa[label], ya[label]) - theil_sen(xa[~label], ya[~label]))
null_difference = np.array(null_difference)
results['difference_q01'] = {'difference': float(observed_difference), 'null_sd': float(null_difference.std()), 'p_one_sided': float((np.sum(null_difference >= observed_difference) + 1) / (len(null_difference) + 1)),
                             'p_two_sided': float((np.sum(np.abs(null_difference) >= abs(observed_difference)) + 1) / (len(null_difference) + 1))}
print('slope(q < 0.1) - slope(q >= 0.1) = %.2f +/- %.2f | permutation of the group labels: one-sided p %.3f, two-sided p %.3f' % (
    observed_difference, null_difference.std(), results['difference_q01']['p_one_sided'], results['difference_q01']['p_two_sided']))

print('\n== Permutation without the orbit-significance strata (field-matched residuals)')
for k, key in enumerate(('giant_planets', 'brown_dwarfs', 'q_below_0.1', 'stellar_companions')):
    d = amplitude_hosts(G[key])
    one_stratum = np.zeros(len(d), dtype=int)
    r = permutation_test(d.log_sin_i.values, d.amp_resid.values, one_stratum, n_perm=N_UNSTRATIFIED, seed=290 + k)
    results['unstratified_' + key] = r
    print('%-18s slope %.2f +/- %.2f | null mean %+.3f | k %d of %d | %.2f sigma' % (key, r['slope'], r['perm_sd'], r['perm_mean'], r['k'], r['B'], r['sigma']), flush=True)

save_json('adjustment.json', results)
print('\nwritten outputs/adjustment.json')
