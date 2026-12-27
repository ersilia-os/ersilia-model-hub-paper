"""Step 20 — endpoints atlas: lay the weighted tiles out on a grid from how strongly they agree.

Each endpoint column (a Model Hub output) with a tier in ``config/atlas_tiers.csv`` is one tile, in its own
curated province (user decision 2026-12-15; until then columns that agreed were merged into one tile, which moved
25 columns out of their province). Pure copies of another column of the same model are left off
(``config/atlas_dropped_copies.csv``). A tile's weight (``src/atlas_tiles.py``; user decision 2026-12-16) is
``(columns of its model) ** -0.5`` (``ATLAS_MODEL_DAMPING``; a model with many columns does not take one share per
column), times 2 if Ersilia built the model, times 2 if the column is in an anti-infective country
(``ATLAS_FOCUS_COUNTRIES``), times 0.5 for substructure flags and motifs; a model's consensus and aggregate
columns weigh ``ATLAS_SUMMARY_FACTOR`` (3) times its largest other column. Tiles of
the same category (the atlas 'countries', with provinces inside them) are grouped into contiguous territories,
and tiles whose columns agree more are placed closer together.

**Affinity (sign-off 2026-11-30).** Top-tail agreement: the symmetrised log enrichment of the top-10,000
compounds of one endpoint inside the top-10,000 of the other (``tail_k10000``), because in practice only
the highest-scoring compounds matter and global |Spearman| tracks tail agreement poorly. A tile's
affinity to another tile is the mean over the pairs of their columns.

**Layout.** Territories are laid out on a square grid of ``ATLAS_GRID`` cells a side, each split into
``ATLAS_GRID_SUBDIV`` x ``ATLAS_GRID_SUBDIV`` sub-cells, in which a tile holds sub-cells in proportion to its
weight (at least one; the grid is filled exactly, with no sea), so a country's or province's area is its summed weight; tile
positions come from classical MDS of ``1 - affinity`` and a top-down capacity-constrained assignment
(``eval_atlas_layout.territory_layout``). This grid is a scaffold: step 22 draws each tile as an
area-weighted Voronoi region around its cells, so tiles are not squares and their areas are exactly
proportional to their weights. Chemical space is one more country of ``ATLAS_CHEM_AREA_CELLS`` pseudo-tiles
(``chem:<model>:area<i>``) that only reserve its area, anchored in the middle, one province per reference
space; step 22 divides each province into the lattice of its self-organizing map of step 21.

Countries and provinces come from the curated ``config/atlas_categories.csv``; Human targets, antivirals,
ToxCast, ChEMBL targets and most substructure flags are excluded there (user decisions 2026-12-01).
Layouts are deterministic (classical MDS, Hungarian assignment, average linkage), so no random seed is
involved.

Models: none run here; inputs are precomputed pair statistics between Model Hub endpoints.

    python 20_endpoint_atlas_layout.py

Outputs (output/20_endpoint_atlas_layout/)
    20_endpoint_categories.csv   endpoint, model_id, kind, country, province, source (all endpoints)
    20_tiles.csv                 tile, n_columns, country, province, weight, cells, mixed
    20_tile_members.csv          endpoint, tile, tier, weight, own country and province
    20_atlas_layout.csv          tile, country, province, row, col, size (one row per sub-cell, incl. Chemical
                                 space; row and col in cells, so a sub-cell spans [row, row + size))
    20_layout_diagnostics.csv    neighbour affinity against the all-pairs baseline, contiguity
    png/, pdf/, figure_cells.json   category map and key (src/plots_atlas.py)
"""

import math
import os
import sys

import numpy as np
import pandas as pd

root = os.path.dirname(os.path.abspath(__file__))
sys.path.append(os.path.join(root, "..", "src"))

from atlas_tiles import (
    allocate_cells,
    build_tiles,
    expand_tiles,
    neighbour_affinity,
)
from default import (
    ATLAS_CATEGORIES_FILE,
    ATLAS_CELL_SWAPS,
    ATLAS_CENTRED_PROVINCES,
    ATLAS_CHEM_ANCHOR,
    ATLAS_CHEM_AREA_CELLS,
    ATLAS_CHEM_COUNTRY,
    ATLAS_CHEM_PROVINCES,
    ATLAS_COMPACT_ITERS,
    ATLAS_COMPACT_PULL,
    ATLAS_CORRELATIONS_FILE,
    ATLAS_DROPPED_COPIES_FILE,
    ATLAS_ERSILIA_FACTOR,
    ATLAS_ERSILIA_REASON,
    ATLAS_FLAG_FACTOR,
    ATLAS_FLAG_MODELS,
    ATLAS_FOCUS_COUNTRIES,
    ATLAS_FOCUS_FACTOR,
    ATLAS_GRID,
    ATLAS_GRID_SUBDIV,
    ATLAS_MODEL_DAMPING,
    ATLAS_ORIENTATION_FILE,
    ATLAS_PROVINCE_MERGES_FILE,
    ATLAS_SPARSE_PSEUDOCOUNT,
    ATLAS_SUMMARY_FACTOR,
    ATLAS_SUMMARY_ROLES,
    ATLAS_SWAP_COUNTRIES,
    ATLAS_TERRITORY_REFERENCE_FILE,
    ATLAS_TIER_WEIGHTS,
    ATLAS_TIERS_FILE,
    ATLAS_TILE_CAP,
    RANDOM_SEED,
)
from eval_atlas_layout import (
    _to_grid_scale,
    assign_categories,
    contiguity_diagnostics,
    embed,
    load_tail_affinity,
    reference_territory_layout,
    sparse_tail_affinity,
    territory_layout,
)
from plots_atlas import save_atlas_figures

config_dir = os.path.join(root, "..", "config")
pairs_dir = os.path.join(root, "..", "output", "19_endpoint_pairs")
cache_dir = os.path.join(root, "..", "data", "processed", "isaura_endpoint_cache")
output_dir = os.path.join(root, "..", "output", "20_endpoint_atlas_layout")
os.makedirs(pairs_dir, exist_ok=True)
os.makedirs(output_dir, exist_ok=True)

TAIL_K = 10_000  # the primary affinity (sign-off 2026-11-30)


def atlas_layout(tiles, tile_aff, reference=None, territory=None):
    """Layout of the atlas as drawn: the weighted tiles plus the Chemical space country.

    The grid is ``ATLAS_GRID`` cells a side, laid out in sub-cells (``ATLAS_GRID_SUBDIV`` per cell and side), and
    the tiles' sub-cell counts are scaled to fill it exactly (``allocate_cells``): the map covers the whole
    square. Every tile is expanded into its cells at its embedding position, so the territory layout gives
    each country and province the area of its summed weights. Chemical space is ``ATLAS_CHEM_AREA_CELLS`` more
    pseudo-tiles (``chem:<model>:area<i>``) that hold no columns, shared equally by the provinces of
    ``ATLAS_CHEM_PROVINCES`` and anchored at ``ATLAS_CHEM_ANCHOR`` (the middle of the map), each province in
    its own quadrant of the country.

    Parameters
    ----------
    tiles : pandas.DataFrame
        From :func:`atlas_tiles.build_tiles`.
    tile_aff : pandas.DataFrame
        Tile x tile affinity, in the same order as ``tiles``.
    reference : dict, optional
        Tile -> ``(row, col)`` reference position (fractions of the sheet). The embedding is rotated or mirrored to
        match these positions best (orthogonal Procrustes), so the map keeps a chosen orientation; tiles without one
        are left out of the fit.
    territory : numpy.ndarray, optional
        Reference map, ``(side, side)`` of ``"country||province"`` (``config/atlas_territory_reference.csv``).
        Countries and provinces are grown from their reference regions (only their borders move, to fit their
        current areas), Chemical space keeps its reference cells, and the country swap and centred-province move
        are skipped (the reference contains them). Inside a province, tiles are placed by the embedding.

    Returns
    -------
    tuple
        ``(layout, grid, cells)``: a DataFrame of ``tile``, ``country``, ``province``, ``row``, ``col``
        (one row per sub-cell, integer sub-cell indices), the grid side in sub-cells, and the sub-cells
        allocated to each tile.
    """
    n_prov = len(ATLAS_CHEM_PROVINCES)
    chem_cells = ATLAS_CHEM_AREA_CELLS * ATLAS_GRID_SUBDIV**2
    per = chem_cells // n_prov
    if per * n_prov != chem_cells:
        raise ValueError(
            "ATLAS_CHEM_AREA_CELLS must be divisible by the number of provinces"
        )
    grid = ATLAS_GRID * ATLAS_GRID_SUBDIV
    cells = allocate_cells(tiles, grid * grid - chem_cells)
    scaffold = expand_tiles(tiles, cells)
    n_tile = len(scaffold)
    xy_by_tile = dict(zip(tiles["tile"], embed(tile_aff)))
    chem, chem_prov = [], []
    for name, model in ATLAS_CHEM_PROVINCES:
        chem += [f"chem:{model}:area{i}" for i in range(per)]
        chem_prov += [name] * per
    xy = np.vstack(
        [np.stack([xy_by_tile[t] for t in scaffold["tile"]]), np.zeros((len(chem), 2))]
    )
    scaffold_country = scaffold["country"].to_numpy()
    scaffold_province = scaffold["province"].fillna("").to_numpy()
    # Orientation (user, 2026-12-15): MDS axes have no fixed sign or angle, so the embedding is rotated or mirrored
    # (no other change) to match the reference map best.
    if reference:
        ref = np.array([reference.get(t, (np.nan, np.nan)) for t in scaffold["tile"]])
        ok = np.isfinite(ref[:, 0])
        x0 = xy[:n_tile][ok].mean(axis=0)
        u, _, vt = np.linalg.svd(
            (xy[:n_tile][ok] - x0).T @ (ref[ok] - ref[ok].mean(axis=0))
        )
        xy[:n_tile] = (xy[:n_tile] - x0) @ (u @ vt)
    if territory is not None:
        # Territory reference (user, 2026-12-15: the earlier organisation was better).
        n_prov = len(ATLAS_CHEM_PROVINCES)
        target = np.zeros((len(xy), 2))
        target[:n_tile] = _to_grid_scale(xy[:n_tile], grid)
        for q in range(n_prov):
            target[n_tile + q * per : n_tile + (q + 1) * per] = grid / 2.0
        countries = np.concatenate([scaffold_country, [ATLAS_CHEM_COUNTRY] * len(chem)])
        provinces = np.concatenate([scaffold_province, chem_prov])
        pinned = countries == ATLAS_CHEM_COUNTRY
        pos = reference_territory_layout(
            target, countries, provinces, grid, territory, pinned
        )
        layout = pd.DataFrame(
            {
                "tile": list(scaffold["tile"]) + chem,
                "country": countries,
                "province": provinces,
                "row": pos[:, 0],
                "col": pos[:, 1],
            }
        )
        return layout, grid, cells
    # Exchange the places of paired countries: each is translated onto the other's centroid, so tiles
    # keep their positions relative to their own country and the layout machinery does the rest.
    for a, b in ATLAS_SWAP_COUNTRIES:
        ia, ib = scaffold_country == a, scaffold_country == b
        if ia.any() and ib.any():
            ca, cb = xy[:n_tile][ia].mean(axis=0), xy[:n_tile][ib].mean(axis=0)
            xy[:n_tile][ia] += cb - ca
            xy[:n_tile][ib] += ca - cb
    # Centred provinces (user, 2026-12-15: Broad-spectrum belongs in the middle of Antibacterial): the province's
    # tiles are moved, together, onto the plain mean of its sibling provinces' centres, i.e. where they meet (a
    # tile-weighted mean would sit inside the largest sibling); the others keep their places.
    for country, province in ATLAS_CENTRED_PROVINCES:
        inc = scaffold_country == country
        inp = inc & (scaffold_province == province)
        siblings = set(scaffold_province[inc]) - {province}
        if inp.any() and siblings:
            target = np.mean(
                [
                    xy[:n_tile][inc & (scaffold_province == s)].mean(axis=0)
                    for s in sorted(siblings)
                ],
                axis=0,
            )
            xy[:n_tile][inp] += target - xy[:n_tile][inp].mean(axis=0)
    fixed = np.full((len(xy), 2), np.nan)
    return _finish_layout(
        tiles, scaffold, chem, chem_prov, xy, fixed, n_tile, per, n_prov, grid, cells
    )


def _finish_layout(
    tiles, scaffold, chem, chem_prov, xy, fixed, n_tile, per, n_prov, grid, cells
):
    """Pin Chemical space at its anchor, run the territory layout and return ``(layout, grid, cells)``."""
    anchor = np.array(ATLAS_CHEM_ANCHOR) * (grid - 1)
    off = math.sqrt(per) / 2.0  # a province's quadrant centre, in cells from the anchor
    for q in range(n_prov):
        rows = n_tile + q * per + np.arange(per)
        fixed[rows] = anchor + np.array([(-off, off)[q // 2], (-off, off)[q % 2]])
    countries = np.concatenate(
        [scaffold["country"].to_numpy(), [ATLAS_CHEM_COUNTRY] * len(chem)]
    )
    provinces = np.concatenate([scaffold["province"].fillna("").to_numpy(), chem_prov])
    pos = territory_layout(
        xy,
        countries,
        provinces,
        grid,
        fixed=fixed,
        pull=ATLAS_COMPACT_PULL,
        iters=ATLAS_COMPACT_ITERS,
        first_countries=[ATLAS_CHEM_COUNTRY],
    )
    for a, b in ATLAS_CELL_SWAPS:
        ia = np.flatnonzero((pos == a).all(axis=1))
        ib = np.flatnonzero((pos == b).all(axis=1))
        # Swaps are picked by eye on one layout; when the tiles change (e.g. the v1 re-release), a picked
        # cell can be empty, so the swap is skipped with a warning instead of stopping the step.
        if len(ia) != 1 or len(ib) != 1:
            print(f"WARNING cell swap {a} <-> {b} skipped: cell not in this layout")
            continue
        print(f"cell swap {a} <-> {b} applied")
        pos[ia[0]], pos[ib[0]] = b, a
    layout = pd.DataFrame(
        {
            "tile": list(scaffold["tile"]) + chem,
            "country": countries,
            "province": provinces,
            "row": pos[:, 0],
            "col": pos[:, 1],
        }
    )
    return layout, grid, cells


def main():
    aff, info = load_tail_affinity(
        os.path.join(pairs_dir, ATLAS_CORRELATIONS_FILE), TAIL_K
    )
    mapping = pd.read_csv(os.path.join(config_dir, ATLAS_CATEGORIES_FILE))
    cats = assign_categories(info, mapping)
    merges = pd.read_csv(os.path.join(config_dir, ATLAS_PROVINCE_MERGES_FILE))
    renamed = {(r.country, r.province): r.merged_into for r in merges.itertuples()}
    cats["province"] = [
        renamed.get((c, p), p) for c, p in zip(cats["country"], cats["province"])
    ]
    info.join(cats).to_csv(os.path.join(output_dir, "20_endpoint_categories.csv"))
    tiers = pd.read_csv(os.path.join(config_dir, ATLAS_TIERS_FILE))
    print(
        f"{len(info)} endpoints in the matrix; {len(tiers)} tiered columns "
        f"(tier counts {tiers['tier'].value_counts().sort_index().to_dict()})"
    )

    # Emphasis per column (user, 2026-12-15 and 2026-12-16): x2 for models built by Ersilia, x2 for columns in the
    # anti-infective countries (the focus of the paper), x0.5 for substructure flags and motifs.
    ersilia = set(tiers.loc[tiers["reason"] == ATLAS_ERSILIA_REASON, "model_id"])
    flag = (tiers["role"] == "flag") | tiers["model_id"].isin(ATLAS_FLAG_MODELS)
    country = (tiers["model_id"] + ":" + tiers["column_name"]).map(cats["country"])
    factor = (
        np.where(tiers["model_id"].isin(ersilia), ATLAS_ERSILIA_FACTOR, 1.0)
        * np.where(country.isin(ATLAS_FOCUS_COUNTRIES), ATLAS_FOCUS_FACTOR, 1.0)
        * np.where(flag, ATLAS_FLAG_FACTOR, 1.0)
    )
    endpoint_factor = dict(zip(tiers["model_id"] + ":" + tiers["column_name"], factor))
    dropped = pd.read_csv(
        os.path.join(config_dir, ATLAS_DROPPED_COPIES_FILE), comment="#"
    )["endpoint"]
    on_atlas = sorted(
        set(tiers["model_id"] + ":" + tiers["column_name"]) - set(dropped)
    )
    aff, sparse = sparse_tail_affinity(
        aff,
        on_atlas,
        cache_dir,
        TAIL_K,
        pseudocount=ATLAS_SPARSE_PSEUDOCOUNT,
        seed=RANDOM_SEED,
        cache_file=os.path.join(output_dir, "20_sparse_affinity.csv"),
    )
    print(
        f"{len(sparse)} sparse columns (fewer than {TAIL_K} compounds above their minimum) "
        "re-scored on their positive compounds"
    )
    tiles, members, tile_aff = build_tiles(
        aff,
        tiers,
        cats,
        ATLAS_TIER_WEIGHTS,
        endpoint_factor=endpoint_factor,
        damping=ATLAS_MODEL_DAMPING,
        summary_roles=ATLAS_SUMMARY_ROLES,
        summary_factor=ATLAS_SUMMARY_FACTOR,
        dropped=dropped,
        tile_cap=ATLAS_TILE_CAP,
    )
    ref = pd.read_csv(os.path.join(config_dir, ATLAS_ORIENTATION_FILE), comment="#")
    ref = ref.set_index("endpoint")[["row", "col"]]
    reference = {
        t: tuple(ref.loc[e])
        for t, e in zip(members["tile"], members["endpoint"])
        if e in ref.index
    }
    terr = pd.read_csv(
        os.path.join(config_dir, ATLAS_TERRITORY_REFERENCE_FILE), comment="#"
    )
    side = int(terr["row"].max()) + 1
    territory = np.full((side, side), "", dtype=object)
    for r in terr.itertuples():
        territory[r.row, r.col] = (
            f"{r.country}||{'' if pd.isna(r.province) else r.province}"
        )
    layout, grid, cells = atlas_layout(
        tiles, tile_aff, reference=reference, territory=territory
    )
    tiles["cells"] = cells
    tiles.round(4).to_csv(os.path.join(output_dir, "20_tiles.csv"), index=False)
    members.round(4).to_csv(
        os.path.join(output_dir, "20_tile_members.csv"), index=False
    )
    mixed = tiles[tiles["mixed"]]
    print(
        f"{len(members)} columns -> {len(tiles)} tiles ({len(dropped)} copies left off), weight "
        f"{tiles['weight'].sum():.1f}, {int(tiles['cells'].sum())} sub-cells; {len(mixed)} tiles hold columns of "
        "more than one province:"
    )
    for t in mixed["tile"]:
        g = members[members["tile"] == t]
        print(
            "  ",
            t,
            mixed.set_index("tile").loc[t, ["country", "province"]].tolist(),
            "<-",
            sorted(set(zip(g["country"], g["province"]))),
        )
    print(
        tiles.groupby(["country", "province"])
        .agg(tiles=("tile", "size"), cells=("cells", "sum"))
        .to_string()
    )

    # Written in cells (the unit of the drawn map): a sub-cell spans [row, row + size) x [col, col + size).
    layout.assign(
        row=layout["row"] / ATLAS_GRID_SUBDIV,
        col=layout["col"] / ATLAS_GRID_SUBDIV,
        size=1.0 / ATLAS_GRID_SUBDIV,
    ).to_csv(os.path.join(output_dir, "20_atlas_layout.csv"), index=False)
    print(
        f"atlas layout: grid {ATLAS_GRID}x{ATLAS_GRID} cells, {grid}x{grid} sub-cells, "
        f"{len(layout)} sub-cells used of {grid * grid}; "
        f"{int((cells == 1).sum())} tiles at the one-sub-cell minimum"
    )

    real = ~layout["tile"].str.startswith("chem:")
    diag = {
        **neighbour_affinity(layout[real], tile_aff),
        **contiguity_diagnostics(
            layout[["row", "col"]].to_numpy(), layout["country"], layout["province"]
        ),
    }
    pd.DataFrame([diag]).to_csv(
        os.path.join(output_dir, "20_layout_diagnostics.csv"), index=False
    )
    print(
        f"neighbouring tiles: mean affinity {diag['neighbours']:.3f} over {diag['n_pairs']} pairs "
        f"(all pairs: {diag['baseline']:.3f}); contiguity country {diag['contig_country']:.3f}, "
        f"province {diag['contig_province']:.3f}"
    )
    save_atlas_figures({"atlas": layout}, pd.DataFrame(), grid, output_dir)


if __name__ == "__main__":
    main()
