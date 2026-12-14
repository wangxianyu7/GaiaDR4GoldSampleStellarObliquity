"""Step 2. Reduce the public TARS catalogue (Boyle, Bouma & Mann 2026) to the small tables used here.

The two TARS tables are not redistributed with this package (table 4 is 13 GB). Download them from Zenodo,
https://doi.org/10.5281/zenodo.19917941 :
    tars_table_2.feather    one row per star with an adopted rotation period
    tars_table_4.feather    one row per searched star and TESS sector
and run
    python 02_extract_tars.py /path/to/tars_table_2.feather /path/to/tars_table_4.feather [output directory]
The extracts are already shipped in ../data/tars/, so this step is only needed to check them. Without the TARS
tables the script explains where to get them and stops.

Outputs (default ../data/tars/):
    id_map.csv                      Gaia DR4 -> DR3 identifier of every host
    tars_t2_hosts.csv               table-2 rows of the hosts: period, amplitude, flags
    tars_t2_host_sectors.csv        per-sector periods and harmonic probabilities of the hosts (Appendix B)
    tars_t4_perstar.csv             per host: number of searched sectors, TESS magnitude, Teff, noise
    tars_field_rotators.parquet     field stars with a period (reference for the amplitudes)
    tars_field_searched.parquet     a 2% random sample of all searched field stars, with a detection flag
Field stars exclude the hosts and the known transiting-planet hosts listed in excluded_from_field.csv."""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
GAIA_DIR = HERE.parent / 'data' / 'gaia'
TARS_DIR = HERE.parent / 'data' / 'tars'
ZENODO = 'https://doi.org/10.5281/zenodo.19917941'

TABLE2_HOST_COLUMNS = ['TICID', 'dr3_source_id', 'teff', 'Tmag', 'BpmRp0', 'ruwe', 'non_single_star', 'parallax', 'adopted_period',
                       'adopted_period_unc', 'median_amplitude', 'n_secs', 'flag_multiple_periods', 'flag_possible_binary',
                       'flag_doubled_period', 'flag_one_cvz_sector', 'final_n_contams']
TABLE2_FIELD_COLUMNS = ['TICID', 'teff', 'Tmag', 'ruwe', 'adopted_period', 'median_amplitude', 'flag_multiple_periods']
TABLE2_SECTOR_COLUMNS = ['TICID', 'dr3_source_id', 'adopted_period', 'flag_doubled_period', 'flag_multiple_periods', 'sectors', 'sector_periods',
                         'sector_match_probs', 'sector_harmonic_probs', 'sector_amplitudes']
TABLE4_COLUMNS = ['TICID', 'dr3_source_id', 'sector', 'best_fit_amplitude', 'p2p_rms', 'signal_score', 'match_prob', 'harmonic_prob',
                  'contamratio', 'num_contams', 'teff', 'Tmag', 'ruwe', 'parallax', 'n_secs_available']


def explain_and_stop(missing):
    """Print where to download the TARS tables and exit with status 0.

    Parameters
    ----------
    missing : str or pathlib.Path
        The table path that was not found, or a note that no path was given.

    Returns
    -------
    None
        Never returns. Calls sys.exit(0).
    """
    print('TARS table not found: %s' % missing)
    print('Please download tars_table_2.feather and tars_table_4.feather from %s' % ZENODO)
    print('and pass their paths to this script. The extracts made from them are already in %s.' % TARS_DIR)
    sys.exit(0)


def build_id_map():
    """Pick one Gaia DR3 identifier per DR4 source from data/gaia/gaia_dr3_neighbourhood.csv.

    Preference order: the same identifier if it exists in DR3, else a probable match, else the smallest angular distance.

    Returns
    -------
    pandas.DataFrame
        One row per DR4 source_id with dr3_source_id, angular_distance, same (bool, identical identifier),
        pm (bool, probable match) and n_dr3_candidates (number of DR3 neighbours).
    """
    neighbours = pd.read_csv(GAIA_DIR / 'gaia_dr3_neighbourhood.csv')
    neighbours['same'] = neighbours.source_id == neighbours.dr3_source_id
    neighbours['pm'] = neighbours.probable_match.astype(str).str.lower().eq('true')
    neighbours = neighbours.sort_values(['source_id', 'same', 'pm', 'angular_distance'], ascending=[True, False, False, True])
    id_map = neighbours.drop_duplicates('source_id')[['source_id', 'dr3_source_id', 'angular_distance', 'same', 'pm']].copy()
    id_map['n_dr3_candidates'] = neighbours.groupby('source_id').size().reindex(id_map.source_id).values
    return id_map


def extract_table2(path, host_dr3, excluded_tic, output_dir):
    """Write the TARS table-2 rows of the hosts and the field rotators, and return the TIC identifiers of all stars with a period.

    Parameters
    ----------
    path : pathlib.Path
        TARS tars_table_2.feather.
    host_dr3 : set of int
        Gaia DR3 source identifiers of the hosts.
    excluded_tic : set of int
        TIC identifiers kept out of the field (known transiting-planet hosts).
    output_dir : pathlib.Path
        Directory for tars_t2_hosts.csv, tars_t2_host_sectors.csv and tars_field_rotators.parquet.

    Returns
    -------
    set of int
        TICID of every star in table 2.

    Notes
    -----
    Field rotators need median_amplitude > 0, a period of 0.3 to 40 d, 3500 <= Teff <= 6500 K and a finite T mag.
    """
    table2 = pd.read_feather(path)
    assert str(table2.dr3_source_id.dtype) == 'int64'
    assert table2.TICID.is_unique
    is_host = table2.dr3_source_id.isin(host_dr3)
    is_excluded = table2.TICID.isin(excluded_tic)
    table2[is_host][TABLE2_HOST_COLUMNS].to_csv(output_dir / 'tars_t2_hosts.csv', index=False)
    table2[is_host][TABLE2_SECTOR_COLUMNS].to_csv(output_dir / 'tars_t2_host_sectors.csv', index=False)
    usable = (table2.median_amplitude > 0) & table2.adopted_period.between(0.3, 40) & table2.teff.between(3500, 6500) & table2.Tmag.notna()
    field = table2[~is_host & ~is_excluded & usable][TABLE2_FIELD_COLUMNS]
    field.to_parquet(output_dir / 'tars_field_rotators.parquet', index=False)
    print('table 2: %d stars with a period; hosts %d; field rotators %d' % (len(table2), int(is_host.sum()), len(field)))
    return set(table2.TICID)


def summarise_searched(rows):
    """Summarise TARS table-4 rows into one row per star.

    Parameters
    ----------
    rows : pandas.DataFrame
        Table-4 rows, one per star and TESS sector (columns of TABLE4_COLUMNS).

    Returns
    -------
    pandas.DataFrame
        One row per TICID with dr3_source_id, tess_nsec (searched sectors), t4_teff (K), t4_Tmag (mag), t4_ruwe,
        t4_parallax (mas), and over valid sectors: tess_nsec_valid, tess_npass, tess_pass_first, tess_log_noise
        (log10 of the median p2p_rms) and tess_contamratio (median contamination ratio).

    Notes
    -----
    A sector is valid if best_fit_amplitude > 0 and p2p_rms > 0. It passes if signal_score > 0.8 and match_prob or
    harmonic_prob > 0.8.
    """
    valid = rows[(rows.best_fit_amplitude > 0) & (rows.p2p_rms > 0)].copy()
    valid['pass'] = ((valid.signal_score > 0.8) & ((valid.match_prob > 0.8) | (valid.harmonic_prob > 0.8))).astype(int)
    all_groups = rows.groupby('TICID')
    valid_groups = valid.groupby('TICID')
    summary = pd.DataFrame({
        'dr3_source_id': all_groups.dr3_source_id.first(),
        'tess_nsec': all_groups.size(),
        't4_teff': all_groups.teff.first(),
        't4_Tmag': all_groups.Tmag.first(),
        't4_ruwe': all_groups.ruwe.first(),
        't4_parallax': all_groups.parallax.first(),
    })
    summary = summary.join(pd.DataFrame({
        'tess_nsec_valid': valid_groups.size(),
        'tess_npass': valid_groups['pass'].sum(),
        'tess_pass_first': valid_groups['pass'].first(),
        'tess_log_noise': np.log10(valid_groups.p2p_rms.median()),
        'tess_contamratio': valid_groups.contamratio.median(),
    })).reset_index()
    return summary


def extract_table4(path, host_dr3, excluded_tic, detected_tic, output_dir):
    """Write the per-host summary of the searched sectors and a 2% sample of the searched field stars.

    Parameters
    ----------
    path : pathlib.Path
        TARS tars_table_4.feather (Arrow IPC file, read batch by batch because it does not fit in memory).
    host_dr3 : set of int
        Gaia DR3 source identifiers of the hosts.
    excluded_tic : set of int
        TIC identifiers kept out of the field.
    detected_tic : set of int
        TIC identifiers with a TARS period (from extract_table2), used for the detection flag det.
    output_dir : pathlib.Path
        Directory for tars_t4_perstar.csv and tars_field_searched.parquet.

    Returns
    -------
    None

    Notes
    -----
    The 2% field sample is the stars with TICID % 50 == 7, a deterministic selection.
    """
    import pyarrow as pa
    import pyarrow.ipc as ipc

    reader = ipc.open_file(pa.memory_map(str(path)))
    columns = [column for column in TABLE4_COLUMNS if column in reader.schema.names]
    host_rows = []
    field_rows = []
    for index in range(reader.num_record_batches):                       # the table is read in pieces; it does not fit in memory
        batch = reader.get_batch(index).select(columns).to_pandas()
        host_rows.append(batch[batch.dr3_source_id.isin(host_dr3)])
        field_rows.append(batch[batch.TICID.values % 50 == 7][['TICID', 'dr3_source_id', 'teff', 'Tmag', 'ruwe', 'parallax']])
    host_rows = pd.concat(host_rows).sort_values(['TICID', 'sector'])
    field = pd.concat(field_rows).drop_duplicates('TICID')

    # a star is "searched" if it has at least one row; sectors with a valid measurement give the noise level
    summary = summarise_searched(host_rows)
    summary.to_csv(output_dir / 'tars_t4_perstar.csv', index=False)

    field = field[~field.dr3_source_id.isin(host_dr3) & ~field.TICID.isin(excluded_tic)].copy()
    field['det'] = field.TICID.isin(detected_tic).astype(int)
    field.to_parquet(output_dir / 'tars_field_searched.parquet', index=False)
    print('table 4: hosts searched %d; field stars sampled %d (%.1f%% with a period)' % (len(summary), len(field), 100 * field.det.mean()))


if __name__ == '__main__':
    if len(sys.argv) < 3:
        explain_and_stop('(no path given)')
    table2_path = Path(sys.argv[1])
    table4_path = Path(sys.argv[2])
    output_dir = Path(sys.argv[3]) if len(sys.argv) > 3 else TARS_DIR
    output_dir.mkdir(parents=True, exist_ok=True)
    if not table2_path.exists():
        explain_and_stop(table2_path)

    id_map = build_id_map()
    id_map.to_csv(output_dir / 'id_map.csv', index=False)
    host_dr3 = set(id_map.dr3_source_id)
    excluded_tic = set(pd.read_csv(TARS_DIR / 'excluded_from_field.csv').TICID)
    print('identifier map: %d DR4 sources, %d with a different DR3 identifier' % (len(id_map), int((~id_map.same).sum())))

    detected_tic = extract_table2(table2_path, host_dr3, excluded_tic, output_dir)
    if not table4_path.exists():
        explain_and_stop(table4_path)
    extract_table4(table4_path, host_dr3, excluded_tic, detected_tic, output_dir)
