"""Step 1. Send the queries in ../queries/*.adql to the Gaia DR4 archive and save the results in ../data/gaia/.

The results are already shipped in ../data/gaia/, so this step is only needed to check them against the archive.
It needs an ESA archive account, with the user name and password in ~/.gaia_credentials (two lines).

Tables queried: nss_orbital_alternative_validation_criteria_k1_a0 (dark-companion validation: P_dark, gold flag,
masses), nss_two_body_orbit and nss_two_body_orbit_supp (orbits), gaia_source, ap_rvs and ap_xp (host parameters),
dr3_neighbourhood (DR4 to DR3 identifiers; TARS is indexed by DR3)."""
import os
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
QUERY_DIR = HERE.parent / 'queries'
OUTPUT_DIR = HERE.parent / 'data' / 'gaia'
CREDENTIALS = Path(os.path.expanduser('~/.gaia_credentials'))
QUERIES = ['orbits_main', 'orbits_supp', 'astrophys', 'gspspec_flags', 'dr3_neighbourhood']

if not CREDENTIALS.exists():
    print('No file %s. The archive tables of Gaia DR4 need a login; create that file with your ESA user name' % CREDENTIALS)
    print('and password on two lines, or use the query results already shipped in %s.' % OUTPUT_DIR)
    sys.exit(0)

from astroquery.gaia import Gaia

Gaia.login(credentials_file=str(CREDENTIALS))
for name in QUERIES:
    query = (QUERY_DIR / (name + '.adql')).read_text()
    table = Gaia.launch_job_async(query).get_results().to_pandas()
    table.columns = [column.lower() for column in table.columns]
    for column in ('source_id', 'dr3_source_id'):
        if column in table:
            table[column] = table[column].astype('int64')      # 19-digit identifiers must stay integers
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    table.to_csv(OUTPUT_DIR / ('gaia_%s.csv' % name), index=False)
    print('%s: %d rows' % (name, len(table)), flush=True)
