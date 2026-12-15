"""Download the Gaia DR4 binary sample of Sagynbayeva & Casey (2026, arXiv:2612.22823) and reduce it to their hosts.

The detection-ratio method, the sample selection and every definition used here are those of S. Sagynbayeva &
A. R. Casey (2026), "Starspots reveal spin-orbit alignment in binaries", https://arxiv.org/abs/2612.22823 . This script
only reproduces their analysis; the method is theirs and differs from ours (Theil-Sen slope of TESS amplitude residuals
with a forward model).

Their selection (Section 2.1):
  1. nss_two_body_orbit solutions of type Orbital or AstroSpectroSB1, orbit significance > 10, G < 15, BP-RP >= 0.6
  2. inside the colour-magnitude region searched by the DR4 rotation pipeline (Distefano et al. 2026, Sect. 2.1),
     with the absolute magnitude from G and the parallax of the orbit solution
  3. orbital inclination uncertainty below 10 deg
The anonymous Gaia TAP service limits a query to 60 s and 50,000 rows, so the query runs in source_id ranges.

Run from the top-level directory (about 20 minutes):  python code/43_fetch_sc_sample.py
Writes data/gaia_sc/sc_hosts.parquet (928,433 hosts) and keeps the raw ranges in data/gaia_sc/raw/ (not in the repository)."""
import io
import time
import urllib.parse
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
FOLDER = ROOT / 'data' / 'gaia_sc'
RAW = FOLDER / 'raw'
TAP = 'https://gea.esac.esa.int/tap-server/tap/sync'
LAST_SOURCE_ID = 6917528997577384320
N_RANGES = 192
QUERY = """
SELECT o.source_id, o.inclination, o.inclination_error, o.significance, o.period, o.parallax AS plx_orb,
       g.phot_g_mean_mag, g.bp_rp,
       v.best_rotation_period, v.mean_fit_amplitude, v.num_valid_segments,
       array_element(v.segments_rotation_period, array_length(v.segments_rotation_period, 1)) AS pts,
       m.m1, m.m2
FROM gaiadr4.nss_two_body_orbit AS o
JOIN gaiadr4.gaia_source AS g ON g.source_id = o.source_id
LEFT JOIN gaiadr4.vari_rotation_modulation AS v ON v.source_id = o.source_id
LEFT JOIN gaiadr4.nss_masses AS m ON m.source_id = o.source_id
WHERE o.source_id >= {low} AND o.source_id < {high}
  AND o.solution_type IN ('Orbital', 'AstroSpectroSB1') AND o.significance > 10
  AND g.phot_g_mean_mag < 15 AND g.bp_rp >= 0.6
"""


def fetch_range(name, low, high):
    """Download one source_id range, splitting it in two if the service limits are hit.

    Parameters
    ----------
    name : str
        File stem for the saved range.
    low, high : int
        source_id range [low, high).

    Returns
    -------
    int
        Number of rows saved.
    """
    target = RAW / ('%s.csv' % name)
    if target.exists():
        return len(pd.read_csv(target))
    request = urllib.parse.urlencode({'REQUEST': 'doQuery', 'LANG': 'ADQL', 'FORMAT': 'csv',
                                      'QUERY': QUERY.format(low=low, high=high)}).encode()
    for attempt in range(4):
        try:
            text = urllib.request.urlopen(TAP, request, timeout=300).read().decode()
        except Exception:
            time.sleep(10 * (attempt + 1))
            continue
        hit_limit = ('QUERY_STATUS' in text and 'ERROR' in text)
        if not hit_limit:
            table = pd.read_csv(io.StringIO(text))
            hit_limit = len(table) >= 49999
        if hit_limit:
            middle = (low + high) // 2
            return fetch_range(name + 'a', low, middle) + fetch_range(name + 'b', middle, high)
        table.to_csv(target, index=False)
        return len(table)
    raise SystemExit('range %s failed after 4 attempts' % name)


def in_rotation_region(colour, abs_g):
    """True inside the colour-magnitude region of the DR4 rotation pipeline (Distefano et al. 2026, Sect. 2.1)."""
    blue_branch = (colour >= 0.6) & (colour < 1.7) & (abs_g > -1.3851 + 4.4 * colour) & (abs_g < 2.873 + 3.545 * colour)
    red_branch = (colour >= 1.7) & (abs_g > 2.0999 + 2.35 * colour) & (abs_g < 0.853 + 4.733 * colour)
    return blue_branch | red_branch


if __name__ == '__main__':
    RAW.mkdir(parents=True, exist_ok=True)
    edges = [LAST_SOURCE_ID * k // N_RANGES for k in range(N_RANGES + 1)]
    with ThreadPoolExecutor(4) as pool:
        counts = list(pool.map(lambda k: fetch_range('r%03d' % k, edges[k], edges[k + 1]), range(N_RANGES)))
    raw = pd.concat([pd.read_csv(f) for f in sorted(RAW.glob('r*.csv'))]).drop_duplicates('source_id')
    print('query rows: %d (Sagynbayeva & Casey: 1,506,838)' % len(raw))

    abs_g = raw.phot_g_mean_mag + 5 * np.log10(raw.plx_orb / 100.0)
    in_region = (raw.plx_orb > 0) & in_rotation_region(raw.bp_rp, abs_g)
    hosts = raw[in_region]
    print('inside the rotation-pipeline region: %d (972,901)' % len(hosts))
    hosts = hosts[hosts.inclination_error < 10]
    print('inclination error below 10 deg: %d hosts (928,433)' % len(hosts))

    hosts = hosts.drop(columns=['inclination_error']).reset_index(drop=True)
    for column in hosts.columns:
        if column != 'source_id':
            hosts[column] = hosts[column].astype('float32')
    hosts.to_parquet(FOLDER / 'sc_hosts.parquet', index=False, compression='zstd')
    print('written data/gaia_sc/sc_hosts.parquet')
