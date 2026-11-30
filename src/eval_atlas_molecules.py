"""Endpoints atlas, example molecules — each molecule's percentile against the full library.

For every endpoint the percentile of a molecule is its position among ALL reference-library
compounds for that column (the 'background'): the share of the background scoring below it, with
ties counted half. Raw percentile only: no direction flip (higher is not 'better' for every
endpoint) and no threshold.

Depends only on numpy / pandas / pyarrow.
"""

import numpy as np
import pandas as pd
import pyarrow.csv as pacsv
import pyarrow.parquet as pq


def background_percentiles(parquet_path, keys, endpoints):
    """Percentile of selected molecules in each endpoint column of the full-library matrix.

    Parameters
    ----------
    parquet_path : str
        Full-library score matrix with a ``key`` column and one column per endpoint
        (``{model_id}:{column}``), as written by step 07.
    keys : sequence of str
        Library keys of the molecules to look up.
    endpoints : sequence of str
        Endpoint ids wanted; those absent from the matrix are returned as all-NaN columns.

    Returns
    -------
    values, percentiles : pandas.DataFrame
        molecule (index = key) x endpoint, raw value and background percentile in [0, 1].
        Molecules not in the matrix, or with a missing value, give NaN.
    """
    schema = pq.ParquetFile(parquet_path).schema.names
    present = [e for e in endpoints if e in schema]
    table = pq.read_table(parquet_path, columns=["key", *present]).to_pandas()
    if "key" not in table.columns:  # step 07 stores the key as the pandas index
        table = table.reset_index()
    sel = table.set_index("key").reindex(list(keys))
    values = pd.DataFrame(np.nan, index=sel.index, columns=list(endpoints))
    pct = values.copy()
    for e in present:
        values[e], pct[e] = _column_percentile(
            table[e].to_numpy(dtype=float), sel[e].to_numpy(dtype=float)
        )
    return values, pct


def _column_percentile(background, v):
    """Mid-rank percentile of ``v`` within ``background`` (NaNs ignored); NaN where ``v`` is NaN."""
    ref = np.sort(background[~np.isnan(background)])
    ok = ~np.isnan(v)
    lo = np.searchsorted(ref, v[ok], side="left")
    hi = np.searchsorted(ref, v[ok], side="right")
    p = np.full(len(v), np.nan)
    p[ok] = (lo + hi) / 2.0 / len(ref)
    return v, p


def background_percentiles_from_csv(path, keys, endpoints):
    """Same as :func:`background_percentiles`, from one model's raw per-library prediction CSV.

    Only the ``key`` column and the wanted output columns are parsed (pyarrow), which is what makes
    the multi-GB per-model files affordable. Endpoint ids are ``{model_id}:{column}``; columns the
    file lacks stay NaN.

    Returns
    -------
    values, percentiles : pandas.DataFrame
        molecule (index = key) x endpoint, as in :func:`background_percentiles`.
    """
    cols = {e: e.split(":", 1)[1] for e in endpoints}
    header = pacsv.open_csv(path).schema.names
    want = [c for c in dict.fromkeys(cols.values()) if c in header]
    table = pacsv.read_csv(
        path, convert_options=pacsv.ConvertOptions(include_columns=["key", *want])
    )
    df = table.to_pandas()
    sel = df.set_index("key").reindex(list(keys))
    values = pd.DataFrame(np.nan, index=sel.index, columns=list(endpoints))
    pct = values.copy()
    for e, c in cols.items():
        if c in want:
            values[e], pct[e] = _column_percentile(
                df[c].to_numpy(dtype=float), sel[c].to_numpy(dtype=float)
            )
    return values, pct


def map_contrast(layout, relative, grid, sigma):
    """How distinguishable are the molecule maps on a given layout?

    Each molecule's map is its percentile minus the average molecule's percentile, endpoint by
    endpoint (the shared pattern removed; endpoints with no value count as 0). The map is smoothed
    on the grid with a Gaussian of ``sigma`` cells (normalised convolution, so edges are not
    shrunk), which is what the eye sees; a layout that places endpoints with related profiles
    together keeps molecule-specific signal after smoothing, one that scatters them averages it out.
    ``sigma = 0`` is layout-independent (a permutation of the cells changes nothing) and is the
    reference.

    Parameters
    ----------
    layout : pandas.DataFrame
        ``endpoint``, ``row``, ``col`` of the layout.
    relative : pandas.DataFrame
        molecule x endpoint relative percentile (NaN allowed).
    grid : int
        Grid side.
    sigma : float
        Smoothing scale in cells.

    Returns
    -------
    dict
        ``contrast``: mean over molecule pairs of ``1 - Pearson r`` between the smoothed maps
        (higher = more distinguishable); ``retained``: mean share of the raw variance that survives
        smoothing.
    """
    from scipy.ndimage import gaussian_filter

    eps = [e for e in layout["endpoint"] if e in relative.columns]
    sub = layout.set_index("endpoint").loc[eps]
    rows, cols = sub["row"].to_numpy(), sub["col"].to_numpy()
    vals = relative[eps].fillna(0.0).to_numpy()
    mask = np.zeros((grid, grid))
    mask[rows, cols] = 1.0
    maps = np.zeros((len(vals), grid, grid))
    maps[:, rows, cols] = vals
    if sigma > 0:
        denom = gaussian_filter(mask, sigma, mode="constant")
        smooth = np.stack(
            [gaussian_filter(m, sigma, mode="constant") for m in maps]
        ) / np.where(denom > 0, denom, 1.0)
    else:
        smooth = maps
    flat = smooth[:, rows, cols]
    r = np.corrcoef(flat)
    iu = np.triu_indices(len(flat), 1)
    raw_var = vals.var(axis=1)
    return {
        "contrast": float(np.nanmean(1.0 - r[iu])),
        "retained": float(
            np.mean(flat.var(axis=1) / np.where(raw_var > 0, raw_var, np.nan))
        ),
    }
