"""Endpoints atlas, tiles — group near-duplicate endpoints into weighted tiles.

The atlas has hundreds of endpoint columns, many of them near-duplicates (the component models of
one Ersilia pathogen model, the same assay predicted by several networks). A tile is a cluster of
columns that agree with each other across the reference library: columns are clustered on their
top-tail affinity (average linkage, so the *mean* affinity inside a cluster is at least ``cut``), and
every cluster becomes one tile.

Weights follow the tiers in ``config/atlas_tiers.csv`` (tier 1, 2, 3 -> weight 4, 2, 1 by default). A
column's weight is its tier weight divided by the number of columns in its cluster, so a cluster of
k near-duplicates counts as about one column, and a tile's weight is the sum of its columns' weights.
The tile's area on the map is proportional to that weight; its value for a molecule is the mean
percentile of its member columns.

Depends only on numpy / pandas / scipy.
"""

import numpy as np
import pandas as pd
from scipy.cluster.hierarchy import fcluster, linkage
from scipy.spatial.distance import squareform


def build_tiles(affinity, tiers, categories, cut, tier_weights):
    """Cluster the tiered endpoint columns into tiles.

    Parameters
    ----------
    affinity : pandas.DataFrame
        Symmetric endpoint x endpoint affinity in [0, 1] (NaN where a pair is absent, counted as 0).
    tiers : pandas.DataFrame
        ``model_id``, ``column_name``, ``tier`` of every column that gets a tile.
    categories : pandas.DataFrame
        Indexed by endpoint (``model_id:column``) with ``country`` and ``province``.
    cut : float
        Mean affinity inside a cluster must be at least this (0.7 = the sign-off value).
    tier_weights : dict
        Weight per tier, e.g. ``{1: 4, 2: 2, 3: 1}``.

    Returns
    -------
    tiles : pandas.DataFrame
        One row per tile: ``tile``, ``n_columns``, ``country``, ``province`` (the province holding the
        most weight), ``weight`` and ``mixed`` (members belong to more than one province).
    members : pandas.DataFrame
        One row per column: ``endpoint``, ``tile``, ``tier``, ``weight``, own ``country`` and
        ``province``.
    tile_affinity : pandas.DataFrame
        Tile x tile affinity, the mean of the member-pair affinities (diagonal 1).

    Raises
    ------
    KeyError
        If a tiered column is not in the affinity matrix.
    """
    tiers = tiers.copy()
    tiers["endpoint"] = tiers["model_id"] + ":" + tiers["column_name"]
    missing = [e for e in tiers["endpoint"] if e not in affinity.index]
    if missing:
        raise KeyError(f"{len(missing)} tiered columns are not in the affinity matrix: {missing[:5]}")
    keep = (categories.loc[tiers["endpoint"], "country"] != "Excluded").to_numpy()
    tiers = tiers[keep].sort_values("endpoint").reset_index(drop=True)
    eps = list(tiers["endpoint"])
    a = np.nan_to_num(affinity.loc[eps, eps].to_numpy(dtype=float), nan=0.0)
    a = np.clip((a + a.T) / 2.0, 0.0, 1.0)
    np.fill_diagonal(a, 1.0)
    link = linkage(squareform(1.0 - a, checks=False), "average")
    cluster = fcluster(link, 1.0 - cut, "distance")
    # Tile ids follow the alphabetical order of each cluster's first column: stable across runs.
    first = pd.Series(range(len(eps))).groupby(cluster).min().sort_values()
    rank = {c: i for i, c in enumerate(first.index)}
    tile_idx = np.array([rank[c] for c in cluster])
    size = np.bincount(tile_idx)
    members = pd.DataFrame(
        {
            "endpoint": eps,
            "tile": [f"tile{t:03d}" for t in tile_idx],
            "tier": tiers["tier"].to_numpy(),
            "weight": tiers["tier"].map(tier_weights).to_numpy(float) / size[tile_idx],
            "country": categories.loc[eps, "country"].to_numpy(),
            "province": categories.loc[eps, "province"].fillna("").to_numpy(),
        }
    )
    rows = []
    for t, g in members.groupby("tile", sort=True):
        by = g.groupby(["country", "province"]).weight.sum().sort_values(ascending=False, kind="stable")
        best = by.index[0]
        rows.append(
            {
                "tile": t,
                "n_columns": len(g),
                "country": best[0],
                "province": best[1],
                "weight": g["weight"].sum(),
                "mixed": len(by) > 1,
            }
        )
    tiles = pd.DataFrame(rows)
    onehot = np.zeros((len(eps), len(tiles)))
    onehot[np.arange(len(eps)), tile_idx] = 1.0
    ta = (onehot.T @ a @ onehot) / np.outer(size, size)
    np.fill_diagonal(ta, 1.0)
    names = list(tiles["tile"])
    return tiles, members, pd.DataFrame(ta, index=names, columns=names)


def allocate_cells(tiles, total):
    """Cells per tile so that the tiles fill exactly ``total`` cells, each in proportion to its weight.

    Largest-remainder rounding of ``weight * total / sum(weight)``, with at least one cell per tile (a tile
    that would round to zero keeps one and the others give up the difference, smallest remainder first).

    Parameters
    ----------
    tiles : pandas.DataFrame
        From :func:`build_tiles`, with ``weight``.
    total : int
        Number of cells to fill; at least the number of tiles.

    Returns
    -------
    numpy.ndarray
        Integer cells per tile, in the order of ``tiles``, summing to ``total``.

    Raises
    ------
    ValueError
        If ``total`` is smaller than the number of tiles.
    """
    n = len(tiles)
    if total < n:
        raise ValueError(f"{total} cells cannot hold {n} tiles")
    raw = tiles["weight"].to_numpy(float) * total / tiles["weight"].sum()
    cells = np.maximum(1, np.floor(raw)).astype(int)
    order = np.argsort(-(raw - np.floor(raw)), kind="stable")
    short = total - cells.sum()
    i = 0
    while short > 0:
        cells[order[i % n]] += 1
        short -= 1
        i += 1
    over = np.argsort(raw - cells, kind="stable")  # most over-allocated first
    i = 0
    while short < 0:
        j = over[i % n]
        if cells[j] > 1:
            cells[j] -= 1
            short += 1
        i += 1
    return cells


def expand_tiles(tiles, cells):
    """One pseudo-cell per allocated cell, the scaffold of the territory layout.

    The country and province territories are laid out on a grid in which every tile occupies its cells, so
    a territory's area is the summed weight of its tiles. The final tile shapes are drawn later by an
    area-weighted Voronoi diagram (``atlas_geography``).

    Parameters
    ----------
    tiles : pandas.DataFrame
        ``tile``, ``country``, ``province``.
    cells : array-like of int
        Cells per tile, from :func:`allocate_cells`.

    Returns
    -------
    pandas.DataFrame
        ``tile``, ``country``, ``province``; one row per cell, tiles in the order given.
    """
    out = tiles.loc[tiles.index.repeat(np.asarray(cells)), ["tile", "country", "province"]]
    return out.reset_index(drop=True)


def neighbour_affinity(layout, tile_affinity):
    """Mean affinity between tiles that touch on the grid, against the mean over all tile pairs.

    Parameters
    ----------
    layout : pandas.DataFrame
        ``tile``, ``row``, ``col`` of every cell (pseudo-cells without a tile column entry in
        ``tile_affinity`` are ignored).
    tile_affinity : pandas.DataFrame
        From :func:`build_tiles`.

    Returns
    -------
    dict
        ``baseline`` (mean over all tile pairs), ``neighbours`` (mean over distinct 4-neighbour tile
        pairs, counted once) and ``n_pairs``.
    """
    cell = {(r, c): t for t, r, c in zip(layout["tile"], layout["row"], layout["col"])}
    pairs = set()
    for (r, c), t in cell.items():
        for step in ((r + 1, c), (r, c + 1)):
            u = cell.get(step)
            if u is not None and u != t and t in tile_affinity.index and u in tile_affinity.index:
                pairs.add(tuple(sorted((t, u))))
    vals = [tile_affinity.at[a, b] for a, b in pairs]
    m = tile_affinity.to_numpy()
    iu = np.triu_indices(len(m), 1)
    return {
        "baseline": float(m[iu].mean()),
        "neighbours": float(np.mean(vals)) if vals else float("nan"),
        "n_pairs": len(vals),
    }
