"""Step 5. Flag the searched gold-sample hosts that are members of a resolved wide binary.

Cross-match on the Gaia DR3 source identifier (kept as 64-bit integers throughout) with the catalog of El-Badry, Rix & Heintz
(2021, MNRAS 506, 2269; file all_columns_catalog.fits.gz from https://zenodo.org/record/4435257, 1.4 GB, not shipped).
A host is flagged when it is either member of a pair whose chance-alignment probability R_chance_align is below 0.1.
Writes data/wide_binaries/gold_wide_binaries.csv, which is shipped, so the other scripts do not need the catalog.

Usage, from the top-level directory:  python code/05_wide_binaries.py /path/to/all_columns_catalog.fits.gz"""
import sys

import numpy as np
import pandas as pd
from astropy.io import fits

from common import DATA, gold_searched_all

R_CHANCE_MAX = 0.1
if len(sys.argv) < 2:
    sys.exit(__doc__)
catalog_path = sys.argv[1]
gold = gold_searched_all()
gold_ids = gold.dr3_source_id.astype(np.int64).values

with fits.open(catalog_path, memmap=False) as hdul:
    data = hdul[1].data
    id1 = np.asarray(data['source_id1'], dtype=np.int64)
    id2 = np.asarray(data['source_id2'], dtype=np.int64)
    separation = np.asarray(data['sep_AU'], dtype=float)
    bound = np.asarray(data['R_chance_align'], dtype=float) < R_CHANCE_MAX
    # one pair per host: a bound pair (R below the limit) if there is one, otherwise any pair; the closest among them
    best = {}
    for own, other in ((id1, id2), (id2, id1)):
        for row in np.where(np.isin(own, gold_ids))[0]:
            host = int(own[row])
            if host not in best or (bound[row], -separation[row]) > (bound[best[host][0]], -separation[best[host][0]]):
                best[host] = (int(row), int(other[row]))
    rows = np.array([best[int(v)][0] if int(v) in best else -1 for v in gold_ids])
    found = rows >= 0
    columns = {}
    for name in ('R_chance_align', 'phot_g_mean_mag1', 'phot_g_mean_mag2'):
        values = np.full(len(gold), np.nan)
        values[found] = np.asarray(data[name][rows[found]], dtype=float)
        columns[name] = values
    binary_type = np.array([''] * len(gold), dtype=object)
    binary_type[found] = np.asarray(data['binary_type'][rows[found]]).astype(str)

out = pd.DataFrame({'source_id': gold.source_id.astype(np.int64).values, 'dr3_source_id': gold_ids, 'in_catalog': found})
out['wide_binary'] = found & (columns['R_chance_align'] < R_CHANCE_MAX)
out['companion_dr3_source_id'] = [best[int(v)][1] if int(v) in best else -1 for v in gold_ids]
out['separation_au'] = np.where(found, separation[np.where(found, rows, 0)], np.nan)
out['R_chance_align'] = columns['R_chance_align']
out['binary_type'] = binary_type
out['host_is_star1'] = [bool(id1[best[int(v)][0]] == int(v)) if int(v) in best else False for v in gold_ids]
out['phot_g_mean_mag1'] = columns['phot_g_mean_mag1']
out['phot_g_mean_mag2'] = columns['phot_g_mean_mag2']
(DATA / 'wide_binaries').mkdir(exist_ok=True)
out.to_csv(DATA / 'wide_binaries' / 'gold_wide_binaries.csv', index=False)
print('searched gold hosts: %d, in the catalog: %d, flagged as wide binaries (R < %.1f): %d' % (len(out), int(found.sum()), R_CHANCE_MAX, int(out.wide_binary.sum())))
