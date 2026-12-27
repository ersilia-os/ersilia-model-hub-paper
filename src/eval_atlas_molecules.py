"""Endpoints atlas, example molecules — each molecule's percentile against the full library.

For every endpoint the percentile of a molecule is its position among ALL reference-library
compounds for that column (the 'background'): the share of the background scoring below it, with
ties counted half. Raw percentile only: no direction flip (higher is not 'better' for every
endpoint) and no threshold.

A tile's percentile is also a percentile of the library (``library_tile_percentiles``): every library
compound gets the tile score (the mean of its percentiles in the tile's columns), and a molecule's
tile percentile is the position of its own score among those of the whole library.

Depends only on numpy / pandas / pyarrow / scipy.
"""

import os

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


def library_percentiles(x):
    """Mid-rank percentile of every library compound in one column (NaN stays NaN).

    Computed with :func:`_column_percentile` itself, so a molecule outside the library with the same value as a
    library compound gets exactly the same number (ties stay ties in later averages and ranks).
    """
    return _column_percentile(x, x)[1]


def consensus_tile_percentiles(
    members, layout, cache_dir, cache_table, column_pct, sigma, floor=1e-3
):
    """Drawn value of every tile: the library percentile of a local consensus of its province.

    With one column per tile, neighbouring tiles of one province that disagree cancel each other on the
    terrain, and a molecule that is active across a province shows as scattered spots (user, 2026-12-15). Each
    compound's score on tile ``t`` is the weighted mean of its column percentiles over ``t`` and the other tiles
    of its province, with a Gaussian weight on the distance between tile centres (``sigma`` cells; tiles of other
    provinces get no weight, so borders stay sharp). A molecule's drawn value is the mid-rank percentile of its
    score among the scores of the whole library, the rule the merged tiles had until 2026-12-15 (step 21): a
    molecule high across a neighbourhood ranks near the top, as a library compound rarely is.

    Parameters
    ----------
    members : pandas.DataFrame
        ``20_tile_members.csv`` (one column per tile: ``endpoint``, ``tile``, ``country``, ``province``).
    layout : pandas.DataFrame
        ``20_atlas_layout.csv`` (``tile``, ``row``, ``col``, ``size``; Chemical space rows are ignored).
    cache_dir, cache_table
        The endpoint cache of step 18 and its ``endpoints_all.csv``.
    column_pct : pandas.DataFrame
        molecule x endpoint, library percentiles of the molecules (NaN = no value).
    sigma : float
        Gaussian scale in grid cells; 0 returns each tile's own column percentile.
    floor : float
        Weights below this are dropped.

    Returns
    -------
    pandas.DataFrame
        molecule x tile, drawn value in [0, 1].
    """
    lay = layout[~layout["tile"].str.startswith("chem:")]
    size = lay.get("size", 1.0)
    centre = (
        lay.assign(r=lay["row"] + size / 2, c=lay["col"] + size / 2)
        .groupby("tile")[["r", "c"]]
        .mean()
    )
    one = members.drop_duplicates("tile").set_index("tile")
    if len(one) != len(members):
        raise ValueError("consensus_tile_percentiles expects one column per tile")
    tiles = list(centre.index)
    endpoint = one.loc[tiles, "endpoint"].to_numpy()
    if sigma <= 0:
        return column_pct.reindex(columns=endpoint).set_axis(tiles, axis=1)
    key = (
        one.loc[tiles, "country"] + "||" + one.loc[tiles, "province"].fillna("")
    ).to_numpy()
    xy = centre.to_numpy()
    d2 = ((xy[:, None, :] - xy[None, :, :]) ** 2).sum(-1)
    w_all = np.exp(-d2 / (2.0 * sigma**2)) * (key[:, None] == key[None, :])
    w_all[w_all < floor] = 0.0
    used = cache_table[cache_table["file"].notna()]
    files = dict(zip(used["model_id"] + ":" + used["endpoint"], used["file"]))
    mol = column_pct.reindex(columns=endpoint).to_numpy(dtype=np.float64)
    n_mol = len(mol)
    # Library compounds and molecules side by side in one float64 matrix (columns = compounds), so a molecule's
    # score is computed by exactly the same arithmetic as a library compound's: a molecule tied with a block of
    # library compounds stays tied with them and takes the block's mid-rank (in float32, or summed in another
    # order, it fell just above or below the whole block, 0 or 1 on flag columns).
    both = None
    for i, e in enumerate(endpoint):
        p = library_percentiles(
            np.load(os.path.join(cache_dir, files[e])).astype(np.float64)
        )
        if both is None:
            both = np.empty((len(endpoint), len(p) + n_mol), dtype=np.float64)
        both[i, : len(p)] = p
        both[i, len(p) :] = mol[:, i]
    n_lib = both.shape[1] - n_mol
    out = {}
    for t in range(len(tiles)):
        nz = np.flatnonzero(w_all[t])
        w = w_all[t, nz][:, None]
        sub = both[nz]
        ok = ~np.isnan(sub)
        wsum = (ok * w).sum(0)
        with np.errstate(invalid="ignore", divide="ignore"):
            score = np.where(
                wsum > 0, (np.where(ok, sub, 0.0) * w).sum(0) / wsum, np.nan
            )
        out[tiles[t]] = _column_percentile(score[:n_lib], score[n_lib:])[1]
    return pd.DataFrame(out, index=column_pct.index)


def library_tile_percentiles(members, cache_dir, cache_table, rows):
    """Percentile of each molecule's tile score among the tile scores of the whole library.

    For every tile, each library compound's score is the mean of its percentiles in the tile's member
    columns (columns without a value are skipped); a molecule's tile percentile is the mid-rank
    percentile of its own score among all library scores. So 0.9 means that 90% of the reference
    library scores lower on that tile, as for a single column.

    Parameters
    ----------
    members : pandas.DataFrame
        Step 20's ``20_tile_members.csv`` (``endpoint`` as ``model:column``, ``tile``).
    cache_dir : str
        The endpoint cache of step 18 (``.npy`` per endpoint, in reference-library order).
    cache_table : pandas.DataFrame
        ``endpoints_all.csv`` of the cache (``model_id``, ``endpoint``, ``file``).
    rows : pandas.Series
        Library row of each molecule, indexed by molecule key.

    Returns
    -------
    tile_pct : pandas.DataFrame
        molecule key x tile, library percentile of the tile score in [0, 1].
    column_pct : pandas.DataFrame
        molecule key x endpoint column, library percentile read from the cache (a check on step 21's
        per-column percentiles).

    Raises
    ------
    KeyError
        If a member column is not in the cache.
    """
    idx = rows.to_numpy()
    tile_pct, column_pct = _tile_percentiles(
        members, cache_dir, cache_table, lambda e, x, p: p[idx]
    )
    return (
        pd.DataFrame(tile_pct, index=rows.index),
        pd.DataFrame(column_pct, index=rows.index),
    )


def tile_percentiles_from_values(members, cache_dir, cache_table, values):
    """Same as :func:`library_tile_percentiles`, for molecules that are not in the library.

    Each molecule's raw value in a column is placed among the library's values of that column (mid-rank
    percentile), its tile score is the mean of its column percentiles in the tile (columns without a value
    skipped), and the tile percentile is the position of that score among the library's tile scores.

    Parameters
    ----------
    members, cache_dir, cache_table
        As in :func:`library_tile_percentiles`.
    values : pandas.DataFrame
        molecule x endpoint (``model:column``) raw values; a member column absent from it is NaN for every
        molecule.

    Returns
    -------
    tile_pct, column_pct : pandas.DataFrame
        molecule x tile and molecule x endpoint column, library percentiles in [0, 1].
    """
    nan = np.full(len(values), np.nan)

    def molecule_pct(e, x, p):
        if e not in values.columns:
            return nan
        return _column_percentile(x, values[e].to_numpy(dtype=float))[1]

    tile_pct, column_pct = _tile_percentiles(
        members, cache_dir, cache_table, molecule_pct
    )
    return (
        pd.DataFrame(tile_pct, index=values.index),
        pd.DataFrame(column_pct, index=values.index),
    )


def _tile_percentiles(members, cache_dir, cache_table, molecule_pct):
    """Library tile scores, and the molecules' tile percentiles among them.

    ``molecule_pct(endpoint, library values, library percentiles)`` gives the molecules' percentiles in one
    column. A molecule's tile score is the mean of its non-missing column percentiles, summed in the same
    order as the library's, so a library molecule gets exactly its library score.
    """
    used = cache_table[cache_table["file"].notna()]
    files = dict(zip(used["model_id"] + ":" + used["endpoint"], used["file"]))
    tile_pct, column_pct = {}, {}
    for tile, eps in members.groupby("tile", sort=False)["endpoint"]:
        total = count = mol_total = mol_count = None
        for e in eps:
            x = np.load(os.path.join(cache_dir, files[e])).astype(np.float64)
            p = library_percentiles(x)
            mp = molecule_pct(e, x, p)
            column_pct[e] = mp
            ok = ~np.isnan(p)
            if total is None:
                total, count = np.zeros(len(p)), np.zeros(len(p))
                mol_total, mol_count = np.zeros(len(mp)), np.zeros(len(mp))
            total[ok] += p[ok]
            count[ok] += 1
            mok = ~np.isnan(mp)
            mol_total[mok] += mp[mok]
            mol_count[mok] += 1
        with np.errstate(invalid="ignore", divide="ignore"):
            score = np.where(count > 0, total / count, np.nan)
            mol_score = np.where(mol_count > 0, mol_total / mol_count, np.nan)
        tile_pct[tile] = _column_percentile(score, mol_score)[1]
    return tile_pct, column_pct


def _normal_name(name):
    """Comparable form of a column name: lower case, no ``rank`` / ``proba`` / ``probability`` token,
    Roman type numerals as digits (``polyketides_type_II`` -> ``polyketides_type_2``)."""
    tokens = [
        t
        for t in name.lower().split("_")
        if t not in ("rank", "proba", "probability", "prob")
    ]
    for i, t in enumerate(tokens[1:], 1):
        if tokens[i - 1] == "type" and t in ("i", "ii", "iii"):
            tokens[i] = str(len(t))
    return "_".join(tokens)


def resolve_columns(header, wanted):
    """Match the wanted column names (from the pair matrix) to the columns of a prediction file.

    The matrix of endpoint pairs was computed from newer releases of some models than the ones staged
    locally, so a few columns are named differently. Matching, in order: exact name; same name ignoring
    case; same name after dropping ``rank`` / ``proba`` / ``probability`` tokens and reading Roman type
    numerals as digits; finally, if exactly one wanted column and one file column remain unmatched, they
    are paired. A ``*_rank`` column is taken to be a monotone transform of the file's score, so its
    percentile against the library equals the percentile of the score (an assumption, reported).

    Parameters
    ----------
    header : sequence of str
        Column names of the prediction file (without ``key`` and ``input``).
    wanted : sequence of str
        Column names wanted.

    Returns
    -------
    dict
        ``{wanted name: (file column, how)}`` for every wanted name that could be matched; ``how`` is
        ``exact``, ``case``, ``normalised`` or ``only-unmatched``.
    """
    header = [h for h in header if h not in ("key", "input")]
    out = {}
    taken = set()
    for how, fn in (
        ("exact", lambda x: x),
        ("case", str.lower),
        ("normalised", _normal_name),
    ):
        index = {}
        for h in header:
            index.setdefault(fn(h), []).append(h)
        for w in wanted:
            hits = index.get(fn(w), [])
            if w not in out and len(hits) == 1 and hits[0] not in taken:
                out[w] = (hits[0], how)
                taken.add(hits[0])
    left_w = [w for w in wanted if w not in out]
    left_h = [h for h in header if h not in taken]
    if len(left_w) == 1 and len(left_h) == 1:
        out[left_w[0]] = (left_h[0], "only-unmatched")
    return out


def background_percentiles_from_csv(path, keys, endpoints):
    """Same as :func:`background_percentiles`, from one model's raw per-library prediction CSV.

    Only the ``key`` column and the wanted output columns are parsed (pyarrow), which is what makes
    the multi-GB per-model files affordable. Endpoint ids are ``{model_id}:{column}``; the file's
    column is found by :func:`resolve_columns`; columns it lacks stay NaN.

    Returns
    -------
    values, percentiles : pandas.DataFrame
        molecule (index = key) x endpoint, as in :func:`background_percentiles`.
    """
    cols = {e: e.split(":", 1)[1] for e in endpoints}
    header = pacsv.open_csv(path).schema.names
    match = resolve_columns(header, list(cols.values()))
    want = list(dict.fromkeys(f for f, _ in match.values()))
    table = pacsv.read_csv(
        path, convert_options=pacsv.ConvertOptions(include_columns=["key", *want])
    )
    df = table.to_pandas()
    sel = df.set_index("key").reindex(list(keys))
    values = pd.DataFrame(np.nan, index=sel.index, columns=list(endpoints))
    pct = values.copy()
    for e, c in cols.items():
        if c in match:
            f = match[c][0]
            values[e], pct[e] = _column_percentile(
                df[f].to_numpy(dtype=float), sel[f].to_numpy(dtype=float)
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
