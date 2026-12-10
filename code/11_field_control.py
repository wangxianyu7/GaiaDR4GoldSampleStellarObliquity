"""Field-star control (Section 3.2): each host is replaced by its eight nearest TARS field stars in sky position, effective
temperature, TESS magnitude and distance; these stars receive the orbital inclination of the host, and their amplitude slope
is measured as for the hosts (Theil-Sen on log10 sin i of the field stars with a detected period of at least 1 d).
Uncertainty: bootstrap over hosts (500 resamples), each host carried with its eight field stars.
Field stars: data/tars/tars_field_searched.parquet (a 2% random sample of all stars searched by TARS, hosts and known planet
hosts excluded); their amplitude residuals use the same 64-star reference as the hosts, with the star itself left out.
A second version addresses the hosts of the amplitude test only: their eight nearest field stars with a detected period, matched
also in rotation period (0.1 dex), so that the control shares the conditioning on detection.
Writes outputs/field_control.json.  Run from the top-level directory:  python code/11_field_control.py"""
import numpy as np
import pandas as pd
from scipy.spatial import cKDTree
from astropy_healpix import healpix_to_lonlat

from common import DATA, PROT_MIN, amplitude_hosts, groups, quality_bad, theil_sen, save_json

N_NEIGHBOURS = 8
TEFF_SCALE = 200.0          # K
TMAG_SCALE = 0.5            # mag
LOG_DISTANCE_SCALE = 0.15   # dex
LOG_PERIOD_SCALE = 0.1      # dex, used only by the control restricted to detected stars
N_BOOT = 500
REF_UNITS = np.array([100.0, 0.05, 0.3])


def unit_vectors(ra_deg, dec_deg):
    ra = np.deg2rad(np.asarray(ra_deg, dtype=float))
    dec = np.deg2rad(np.asarray(dec_deg, dtype=float))
    return np.column_stack([np.cos(dec) * np.cos(ra), np.cos(dec) * np.sin(ra), np.sin(dec)])


def matching_coordinates(ra, dec, teff, tmag, distance, sky_scale_deg):
    sky = unit_vectors(ra, dec) / (2 * np.sin(np.deg2rad(sky_scale_deg) / 2))
    return np.column_stack([sky, np.asarray(teff) / TEFF_SCALE, np.asarray(tmag) / TMAG_SCALE, np.log10(np.asarray(distance)) / LOG_DISTANCE_SCALE])


def load_field_stars():
    field = pd.read_parquet(DATA / 'tars' / 'tars_field_searched.parquet')
    field = field[np.isfinite(field.teff) & field.teff.between(3000, 7000) & field.Tmag.notna() & (field.parallax > 2)].copy()
    # sky position: centre of the level-12 HEALPix cell encoded in the Gaia DR3 source identifier
    lon, lat = healpix_to_lonlat(field.dr3_source_id.values // 2 ** 35, nside=4096, order='nested')
    field['ra'] = lon.deg
    field['dec'] = lat.deg
    field['dist'] = 1000.0 / field.parallax
    rotators = pd.read_parquet(DATA / 'tars' / 'tars_field_rotators.parquet')
    field = field.merge(rotators[['TICID', 'adopted_period', 'median_amplitude']].drop_duplicates('TICID'), on='TICID', how='left')
    field['log_amp'] = np.log10(field.median_amplitude.where(field.median_amplitude > 0))
    reference = rotators[(rotators.ruwe < 1.25) & (~rotators.flag_multiple_periods.astype(bool))]
    tree = cKDTree(np.column_stack([reference.teff, np.log10(reference.adopted_period), reference.Tmag]) / REF_UNITS)
    ref_log_amp = np.log10(reference.median_amplitude.values)
    usable = (field.det == 1) & field.log_amp.notna() & field.teff.between(3500, 6500) & field.adopted_period.between(0.3, 40)
    points = np.column_stack([field.teff[usable], np.log10(field.adopted_period[usable]), field.Tmag[usable]]) / REF_UNITS
    distances, indices = tree.query(points, k=65)
    neighbour = ref_log_amp[indices]
    is_self = reference.TICID.values[indices[:, 0]] == field.TICID[usable].values      # the star itself is its own nearest reference star
    without_self = np.where(is_self[:, None], neighbour[:, 1:], neighbour[:, :64])
    field['amp_resid'] = np.nan
    field.loc[usable, 'amp_resid'] = field.log_amp[usable].values - np.median(without_self, axis=1)
    return field.reset_index(drop=True)


def control(hosts, field, sky_scale_deg, seed, detected_only=False):
    """With detected_only, hosts are those of the amplitude test, the field stars are those with a detected period of at least
    1 d and an amplitude residual, and the matching also uses the rotation period."""
    hosts = hosts.reset_index(drop=True)
    if detected_only:
        field = field[field.amp_resid.notna() & (field.adopted_period >= PROT_MIN)].reset_index(drop=True)
    field_points = matching_coordinates(field.ra, field.dec, field.teff, field.Tmag, field.dist, sky_scale_deg)
    host_points = matching_coordinates(hosts.ra, hosts.dec, hosts.t4_teff.fillna(hosts.t4_teff.median()), hosts.t4_Tmag.fillna(hosts.t4_Tmag.median()),
                                       hosts.dist, sky_scale_deg)
    if detected_only:
        field_points = np.column_stack([field_points, np.log10(field.adopted_period.values) / LOG_PERIOD_SCALE])
        host_points = np.column_stack([host_points, np.log10(hosts.prot.values) / LOG_PERIOD_SCALE])
    tree = cKDTree(field_points)
    _, idx = tree.query(host_points, k=N_NEIGHBOURS)

    def stack(rows):
        star = idx[rows].ravel()
        host = np.repeat(rows, N_NEIGHBOURS)
        ok = np.isfinite(field.amp_resid.values[star]) & (field.adopted_period.values[star] >= PROT_MIN)
        return theil_sen(hosts.log_sin_i.values[host][ok], field.amp_resid.values[star][ok]), int(ok.sum())

    slope, n = stack(np.arange(len(hosts)))
    rng = np.random.default_rng(seed)
    boots = [stack(rng.integers(0, len(hosts), len(hosts)))[0] for _ in range(N_BOOT)]
    sep = np.rad2deg(np.arccos(np.clip(np.einsum('ij,ikj->ik', unit_vectors(hosts.ra, hosts.dec), unit_vectors(field.ra.values, field.dec.values)[idx]), -1, 1)))
    return {'slope': slope, 'sd': float(np.std(boots)), 'N_field_amp': n, 'N_hosts': len(hosts), 'median_sky_sep_deg': float(np.median(sep)),
            'median_dTmag': float(np.nanmedian(np.abs(field.Tmag.values[idx] - hosts.t4_Tmag.values[:, None]))),
            'median_dTeff': float(np.nanmedian(np.abs(field.teff.values[idx] - hosts.t4_teff.values[:, None])))}


if __name__ == '__main__':
    field = load_field_stars()
    print('field stars %d, with an amplitude residual %d' % (len(field), int(field.amp_resid.notna().sum())))
    G = groups()
    results = {}
    for sky in (2.5, 5.0):
        for k, name in enumerate(['giant_planets', 'brown_dwarfs']):
            hosts = G[name][~quality_bad(G[name])]
            r = control(hosts, field, sky, 11 + k)
            results['%s_sky%.1f' % (name, sky)] = r
            print('sky scale %.1f deg, %-14s field-star slope %+.3f +/- %.3f (%d field stars with amplitude, %d hosts) | median sky separation %.2f deg, |dT| %.2f mag, |dTeff| %.0f K' % (
                sky, name, r['slope'], r['sd'], r['N_field_amp'], r['N_hosts'], r['median_sky_sep_deg'], r['median_dTmag'], r['median_dTeff']), flush=True)
    for k, name in ((2, 'q_below_0.1'),):
        hosts = amplitude_hosts(G[name])
        r = control(hosts, field, 5.0, 21 + k, detected_only=True)
        results['detected_%s' % name] = r
        print('detected hosts and detected field stars, period-matched, %-14s field-star slope %+.3f +/- %.3f (%d field stars, %d hosts) | median sky separation %.2f deg, |dT| %.2f mag, |dTeff| %.0f K' % (
            name, r['slope'], r['sd'], r['N_field_amp'], r['N_hosts'], r['median_sky_sep_deg'], r['median_dTmag'], r['median_dTeff']), flush=True)
    save_json('field_control.json', results)
    print('written outputs/field_control.json')
