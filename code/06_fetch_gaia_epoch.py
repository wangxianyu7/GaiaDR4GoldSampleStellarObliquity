"""How data/gaia_epoch/ was made (not needed to rerun the analysis; Appendix E).

1. Gaia DR4 Ca II triplet chromospheric activity index (gaiadr4.ap_emission) of all 1800 gold hosts
   -> data/gaia_epoch/ca_irt_activity_hosts.csv
2. Gaia DR4 G-band epoch photometry of all 1800 gold hosts, anonymous DataLink (EPOCH_PHOTOMETRY, DATAMODEL_STANDARD),
   20 sources per request, 4 requests at a time, one parquet per batch, resumable
   -> data/gaia_epoch/epoch_photometry_g_hosts.parquet
Takes a few hours (about 20 s per source on the archive in 2026 December).
Usage, from the top-level directory:  python code/06_fetch_gaia_epoch.py
"""
import time
import warnings
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pandas as pd
from astroquery.gaia import Gaia

from common import DATA, gold_all

warnings.filterwarnings('ignore')
OUT_DIR = DATA / 'gaia_epoch'
RAW = OUT_DIR / 'raw'
RAW.mkdir(parents=True, exist_ok=True)
ids = np.unique(gold_all().source_id.values.astype('int64'))

# 1. activity index; IN-lists of 400 ids stay below the row limit of anonymous queries
parts = []
for k in range(0, len(ids), 400):
    query = ('SELECT source_id, activityindex, activityindex_uncertainty, activityindex_input, activityflux '
             'FROM gaiadr4.ap_emission WHERE source_id IN (%s)' % ','.join(str(int(i)) for i in ids[k:k + 400]))
    part = Gaia.launch_job_async(query).get_results().to_pandas()
    part.columns = [c.lower() for c in part.columns]
    parts.append(part)
activity = pd.concat(parts, ignore_index=True)
activity['source_id'] = activity.source_id.astype('int64')
activity.to_csv(OUT_DIR / 'ca_irt_activity_hosts.csv', index=False)
print('activity index: %d rows' % len(activity), flush=True)

# 2. epoch photometry
KEEP = ['transit_id', 'g_obs_time', 'g_flux', 'g_flux_error', 'g_mag']
batches = [ids[k:k + 20] for k in range(0, len(ids), 20)]


def fetch(n):
    """Download the Gaia DR4 G-band epoch photometry of one batch of hosts into raw/batch_<n>.parquet.

    Parameters
    ----------
    n : int
        Index into batches (20 DR4 source identifiers each).

    Returns
    -------
    None

    Notes
    -----
    Skips batches already on disk, so reruns resume. Up to 5 attempts with 60 s pauses. A batch that still fails is
    left for the next run.
    """
    target = RAW / ('batch_%03d.parquet' % n)
    if target.exists():
        return
    for attempt in range(5):
        try:
            out = Gaia.load_data(ids=[int(i) for i in batches[n]], data_release='Gaia DR4', retrieval_type='EPOCH_PHOTOMETRY',
                                 data_structure='DATAMODEL_STANDARD', format='votable', verbose=False)
            break
        except Exception as error:
            print('batch %d attempt %d: %s' % (n, attempt, str(error)[:120].replace('\n', ' ')), flush=True)
            time.sleep(60)
    else:
        print('batch %d failed; rerun to resume' % n, flush=True)
        return
    frames = []
    for key, tables in out.items():
        table = tables[0].to_table()
        frame = pd.DataFrame({c: np.asarray(table[c]) for c in KEEP})
        frame.insert(0, 'source_id', np.int64(key.rsplit('_', 1)[1].split('.')[0]))
        frames.append(frame)
    pd.concat(frames, ignore_index=True).to_parquet(target)
    print('batch %d/%d' % (n + 1, len(batches)), flush=True)


with ThreadPoolExecutor(4) as pool:
    list(pool.map(fetch, range(len(batches))))
files = sorted(RAW.glob('batch_*.parquet'))
if len(files) == len(batches):
    pd.concat([pd.read_parquet(f) for f in files], ignore_index=True).to_parquet(OUT_DIR / 'epoch_photometry_g_hosts.parquet', index=False)
    print('written data/gaia_epoch/epoch_photometry_g_hosts.parquet', flush=True)
