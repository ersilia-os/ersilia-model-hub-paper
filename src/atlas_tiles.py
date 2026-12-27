"""Endpoints atlas, tiles: one tile per endpoint column, with a weight that sets its area.

Every tiered column of ``config/atlas_tiers.csv`` is one tile, in its own curated province (user decision
2026-12-15: "one endpoint, one tile"). Until then, columns whose top-10,000 compounds agreed (mean affinity
at least 0.7) were merged into one tile, which put 25 columns outside their province (for example the
*S. aureus* model ``eos18ie`` inside Gram-negative; see ``docs/2026-12-15_atlas_layout_audit.md``). Pure
copies of another column of the same model (``config/atlas_dropped_copies.csv``) are left off.

A column's weight is its tier weight (tier 1, 2, 3 -> 4, 2, 1), times ``(columns of its model) ** -damping``
(a model with many columns does not take one share per column), times ``1 + gain * steps`` (analysis steps of
the paper that name the model), times its endpoint factor (evidence from the paper per column). A model's
summary columns (consensus and aggregate scores) are sized at ``summary_factor`` times the model's largest
other column, so a model's headline readout is its largest tile.

Depends only on numpy / pandas.
"""

import hashlib
import json
import os

import numpy as np
import pandas as pd

LAYOUT_FINGERPRINT_FILE = "21_layout_fingerprint.json"


def layout_fingerprint(atlas_dir):
    """SHA-256 of the step 20 tile tables, the identity of a layout's tiles.

    Tile names (``tile000``, ...) are reused by every step 20 run, so a table keyed by tile name is only
    valid for the run that wrote it. Steps that key values by tile store this fingerprint next to them,
    and steps that read those values check it (:func:`check_layout_fingerprint`).

    Parameters
    ----------
    atlas_dir : str
        Folder with ``20_tiles.csv`` and ``20_tile_members.csv``.

    Returns
    -------
    str
        Hex digest.
    """
    h = hashlib.sha256()
    for name in ("20_tiles.csv", "20_tile_members.csv"):
        with open(os.path.join(atlas_dir, name), "rb") as f:
            h.update(f.read())
    return h.hexdigest()


def write_layout_fingerprint(atlas_dir, out_dir):
    """Record which step 20 layout the tile-keyed tables in ``out_dir`` were built from."""
    with open(os.path.join(out_dir, LAYOUT_FINGERPRINT_FILE), "w") as f:
        json.dump({"layout": layout_fingerprint(atlas_dir)}, f)


def check_layout_fingerprint(atlas_dir, values_dir):
    """Stop when the tile-keyed tables in ``values_dir`` come from another step 20 layout.

    Raises
    ------
    SystemExit
        If the fingerprint is missing or does not match the current layout.
    """
    path = os.path.join(values_dir, LAYOUT_FINGERPRINT_FILE)
    if not os.path.exists(path):
        raise SystemExit(
            f"{values_dir} has no {LAYOUT_FINGERPRINT_FILE}: it may come from an older step 20 layout. "
            "Re-run the step that wrote it (21, or 32 --stage map)."
        )
    with open(path) as f:
        stored = json.load(f)["layout"]
    if stored != layout_fingerprint(atlas_dir):
        raise SystemExit(
            f"{values_dir} was built for another step 20 layout (tile names would point at the wrong "
            "columns). Re-run the step that wrote it (21, or 32 --stage map)."
        )


def cap_shares(weights, cap):
    """Limit every weight to ``cap`` of the total, handing the excess to the others in proportion.

    Parameters
    ----------
    weights : numpy.ndarray
        Tile weights (positive).
    cap : float or None
        Largest share of the total any weight may hold, in (0, 1); None leaves the weights as they are.

    Returns
    -------
    numpy.ndarray
        Weights with the same total and no weight above ``cap`` of it.
    """
    w = np.asarray(weights, dtype=float).copy()
    if cap is None:
        return w
    total = w.sum()
    limit = cap * total
    if limit * len(w) < total:
        raise ValueError(f"A cap of {cap} of the total cannot hold {len(w)} tiles")
    for _ in range(100):
        over = w > limit * (1 + 1e-12)
        if not over.any():
            break
        excess = (w[over] - limit).sum()
        w[over] = limit
        free = ~over & (w < limit)
        w[free] += excess * w[free] / w[free].sum()
    return w


def build_tiles(
    affinity,
    tiers,
    categories,
    tier_weights,
    footprint=None,
    damping=0.0,
    gain=0.0,
    endpoint_factor=None,
    summary_roles=(),
    summary_factor=1.0,
    dropped=(),
    tile_cap=None,
):
    """One weighted tile per tiered endpoint column.

    Parameters
    ----------
    affinity : pandas.DataFrame
        Symmetric endpoint x endpoint affinity in [0, 1] (NaN where a pair is absent, counted as 0).
    tiers : pandas.DataFrame
        ``model_id``, ``column_name``, ``tier`` and ``role`` of every column that gets a tile.
    categories : pandas.DataFrame
        Indexed by endpoint (``model_id:column``) with ``country`` and ``province``.
    tier_weights : dict
        Weight per tier, e.g. ``{1: 4, 2: 2, 3: 1}``.
    footprint : dict, optional
        Analysis steps of the paper that name each model (``model_id`` -> steps); missing models count 0.
    damping : float
        A model's columns are weighted by ``(columns of the model) ** -damping`` (0 = as the tiers alone, 1 = one
        share per model).
    gain : float
        Columns are weighted by ``1 + gain * steps`` of their model.
    endpoint_factor : dict, optional
        Importance factor per endpoint (``model_id:column`` -> factor, default 1), multiplied into the weight.
    summary_roles : iterable of str
        Values of ``role`` that mark a model's summary columns (consensus, aggregate).
    summary_factor : float
        A summary column weighs this many times the largest other column of its model (its own weight if the
        model has no other column).
    dropped : iterable of str
        Endpoints left off the atlas (pure copies).
    tile_cap : float, optional
        Largest share of the summed weight a tile may hold (see :func:`cap_shares`); None for no cap.

    Returns
    -------
    tiles : pandas.DataFrame
        One row per tile: ``tile``, ``n_columns`` (always 1), ``country``, ``province``, ``weight`` and
        ``mixed`` (always False; kept for the readers of the tile table).
    members : pandas.DataFrame
        One row per column: ``endpoint``, ``tile``, ``tier``, ``weight``, ``country``, ``province`` and the
        weight's terms ``tier_weight``, ``damping``, ``footprint``, ``endpoint_factor``, ``summary``.
    tile_affinity : pandas.DataFrame
        Tile x tile affinity (the columns' own affinity, NaN as 0, symmetrised; diagonal 1).

    Raises
    ------
    KeyError
        If a tiered column is not in the affinity matrix.
    """
    tiers = tiers.copy()
    tiers["endpoint"] = tiers["model_id"] + ":" + tiers["column_name"]
    tiers = tiers[~tiers["endpoint"].isin(set(dropped))]
    missing = [e for e in tiers["endpoint"] if e not in affinity.index]
    if missing:
        raise KeyError(
            f"{len(missing)} tiered columns are not in the affinity matrix: {missing[:5]}"
        )
    keep = (categories.loc[tiers["endpoint"], "country"] != "Excluded").to_numpy()
    tiers = tiers[keep].sort_values("endpoint").reset_index(drop=True)
    eps = list(tiers["endpoint"])
    n_model = tiers.groupby("model_id")["model_id"].transform("size").to_numpy(float)
    steps = tiers["model_id"].map(footprint or {}).fillna(0).to_numpy(float)
    terms = pd.DataFrame(
        {
            "tier_weight": tiers["tier"].map(tier_weights).to_numpy(float),
            "damping": n_model**-damping,
            "footprint": 1.0 + gain * steps,
            "endpoint_factor": tiers["endpoint"]
            .map(endpoint_factor or {})
            .fillna(1.0)
            .to_numpy(float),
            "summary": tiers["role"].isin(set(summary_roles)).to_numpy(),
        }
    )
    w = pd.Series(
        terms["tier_weight"]
        * terms["damping"]
        * terms["footprint"]
        * terms["endpoint_factor"]
    )
    largest = w.where(~terms["summary"]).groupby(tiers["model_id"]).transform("max")
    w = w.where(~terms["summary"] | largest.isna(), summary_factor * largest)
    # Keep the summed weight at the summed tier weight, so weights stay on the scale of the tiers.
    w = w * terms["tier_weight"].sum() / w.sum()
    w = pd.Series(cap_shares(w.to_numpy(), tile_cap))
    tile_ids = [f"tile{i:03d}" for i in range(len(eps))]
    members = pd.DataFrame(
        {
            "endpoint": eps,
            "tile": tile_ids,
            "tier": tiers["tier"].to_numpy(),
            "weight": w.to_numpy(),
            "country": categories.loc[eps, "country"].to_numpy(),
            "province": categories.loc[eps, "province"].fillna("").to_numpy(),
        }
    )
    members = pd.concat([members, terms], axis=1)
    tiles = pd.DataFrame(
        {
            "tile": tile_ids,
            "n_columns": 1,
            "country": members["country"],
            "province": members["province"],
            "weight": members["weight"],
            "mixed": False,
        }
    )
    a = np.nan_to_num(affinity.loc[eps, eps].to_numpy(dtype=float), nan=0.0)
    a = np.clip((a + a.T) / 2.0, 0.0, 1.0)
    np.fill_diagonal(a, 1.0)
    return tiles, members, pd.DataFrame(a, index=tile_ids, columns=tile_ids)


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
    out = tiles.loc[
        tiles.index.repeat(np.asarray(cells)), ["tile", "country", "province"]
    ]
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
            if (
                u is not None
                and u != t
                and t in tile_affinity.index
                and u in tile_affinity.index
            ):
                pairs.add(tuple(sorted((t, u))))
    vals = [tile_affinity.at[a, b] for a, b in pairs]
    m = tile_affinity.to_numpy()
    iu = np.triu_indices(len(m), 1)
    return {
        "baseline": float(m[iu].mean()),
        "neighbours": float(np.mean(vals)) if vals else float("nan"),
        "n_pairs": len(vals),
    }
