"""Detection threshold of the simulations (Section 3.3): the log10 amplitude below which TARS rarely reports a rotation period,
as a function of TESS magnitude.  It is the 2.5th (and, for reference, the 1st) percentile of the log amplitudes of TARS field
rotators with 3800 <= Teff <= 5800 K in 0.5-mag bins from T = 6.5 to 15, keeping bins with more than 150 stars.
Writes data/selection/detection_threshold.json.  Run from the top-level directory:  python code/04_detection_threshold.py [--check]
With --check the result is only compared with the file already there."""
import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd

from common import DATA

field = pd.read_parquet(DATA / 'tars' / 'tars_field_rotators.parquet')
field = field[field.teff.between(3800, 5800) & (field.median_amplitude > 0)]
log_amp = np.log10(field.median_amplitude.values)
tmag = field.Tmag.values

result = {}
for percentile in (2.5, 1.0):
    centres = []
    levels = []
    for low in np.arange(6.5, 15.0, 0.5):
        inside = log_amp[(tmag >= low) & (tmag < low + 0.5)]
        if len(inside) > 150:
            centres.append(float(low + 0.25))
            levels.append(float(np.percentile(inside, percentile)))
    result['%.1f' % percentile] = {'tmag': centres, 'log_amp': levels}

path = DATA / 'selection' / 'detection_threshold.json'
if '--check' in sys.argv:
    TOLERANCE = 1e-6      # dex
    shipped = json.loads(Path(path).read_text())
    failed = []
    for key in result:
        same_bins = shipped[key]['tmag'] == result[key]['tmag']
        difference = np.max(np.abs(np.array(shipped[key]['log_amp']) - np.array(result[key]['log_amp']))) if same_bins else np.inf
        print('percentile %s: same bins %s, largest difference from the shipped file %.2e dex' % (key, same_bins, difference))
        if not same_bins or difference > TOLERANCE:
            failed.append(key)
    if failed:
        sys.exit('the shipped thresholds differ from the recomputed ones for percentile(s) %s' % ', '.join(failed))
else:
    path.write_text(json.dumps(result))
    print('written', path)
