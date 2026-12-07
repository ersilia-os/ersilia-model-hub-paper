"""Step 20 — endpoints atlas: lay the weighted tiles out on a grid from how strongly they agree.

Each endpoint column (a Model Hub output) with a tier in ``config/atlas_tiers.csv`` is a candidate tile.
Columns that agree across the reference library are clustered into one tile (``src/atlas_tiles.py``:
average linkage on the top-tail affinity, mean affinity inside a tile at least
``ATLAS_REDUNDANCY_AFFINITY``), and a tile's weight is the sum of its columns' weights: tier weight, times
a model-aware factor (``ATLAS_MODEL_DAMPING``, ``ATLAS_FOOTPRINT_GAIN``; a model with many columns no longer takes
one share per column, and one the paper names in more analysis steps takes more), divided by the size of its
cluster, so near-duplicates count as one; no tile may exceed ``ATLAS_TILE_CAP`` of the total. Tiles of the same category (the atlas
'countries', with provinces inside them) are grouped into contiguous territories, and tiles whose
columns agree more are placed closer together.

**Affinity (sign-off 2026-11-30).** Top-tail agreement: the symmetrised log enrichment of the top-10,000
compounds of one endpoint inside the top-10,000 of the other (``tail_k10000``), because in practice only
the highest-scoring compounds matter and global |Spearman| tracks tail agreement poorly. A tile's
affinity to another tile is the mean over the pairs of their columns.

**Layout.** Territories are laid out on a square grid in which a tile holds about as many cells as its
weight (the grid is filled exactly, with no sea), so a country's or province's area is its summed weight; tile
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
    20_atlas_layout.csv          tile, country, province, row, col (one row per cell, incl. Chemical space)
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

from atlas_tiles import (  # noqa: E402
    allocate_cells,
    build_tiles,
    expand_tiles,
    neighbour_affinity,
)
from default import (  # noqa: E402
    ATLAS_CATEGORIES_FILE,
    ATLAS_CHEM_ANCHOR,
    ATLAS_CELL_SWAPS,
    ATLAS_COMPACT_ITERS,
    ATLAS_COMPACT_PULL,
    ATLAS_SWAP_COUNTRIES,
    ATLAS_CHEM_AREA_CELLS,
    ATLAS_CHEM_COUNTRY,
    ATLAS_CHEM_PROVINCES,
    ATLAS_CORRELATIONS_FILE,
    ATLAS_REDUNDANCY_AFFINITY,
    ATLAS_ENDPOINT_FACTORS_FILE,
    ATLAS_PROVINCE_MERGES_FILE,
    ATLAS_FOOTPRINT_FILE,
    ATLAS_FOOTPRINT_GAIN,
    ATLAS_MODEL_DAMPING,
    ATLAS_TILE_CAP,
    ATLAS_TIER_WEIGHTS,
    ATLAS_TIERS_FILE,
)
from eval_atlas_layout import (  # noqa: E402
    assign_categories,
    contiguity_diagnostics,
    embed,
    load_tail_affinity,
    territory_layout,
)
from plots_atlas import save_atlas_figures  # noqa: E402

config_dir = os.path.join(root, "..", "config")
pairs_dir = os.path.join(root, "..", "output", "19_endpoint_pairs")
output_dir = os.path.join(root, "..", "output", "20_endpoint_atlas_layout")
os.makedirs(pairs_dir, exist_ok=True)
os.makedirs(output_dir, exist_ok=True)

TAIL_K = 10_000  # the primary affinity (sign-off 2026-11-30)


def atlas_layout(tiles, tile_aff):
    """Layout of the atlas as drawn: the weighted tiles plus the Chemical space country.

    The grid is the smallest square holding the summed tile weight plus the Chemical space cells, and the
    tiles' cell counts are scaled to fill it exactly (``allocate_cells``): the map covers the whole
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

    Returns
    -------
    tuple
        ``(layout, grid, cells)``: a DataFrame of ``tile``, ``country``, ``province``, ``row``, ``col``
        (one row per cell), the grid side, and the cells allocated to each tile.
    """
    n_prov = len(ATLAS_CHEM_PROVINCES)
    per = ATLAS_CHEM_AREA_CELLS // n_prov
    if per * n_prov != ATLAS_CHEM_AREA_CELLS:
        raise ValueError(
            "ATLAS_CHEM_AREA_CELLS must be divisible by the number of provinces"
        )
    grid = math.ceil(math.sqrt(tiles["weight"].sum() + ATLAS_CHEM_AREA_CELLS))
    cells = allocate_cells(tiles, grid * grid - ATLAS_CHEM_AREA_CELLS)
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
    # Exchange the places of paired countries: each is translated onto the other's centroid, so tiles
    # keep their positions relative to their own country and the layout machinery does the rest.
    scaffold_country = scaffold["country"].to_numpy()
    for a, b in ATLAS_SWAP_COUNTRIES:
        ia, ib = scaffold_country == a, scaffold_country == b
        if ia.any() and ib.any():
            ca, cb = xy[:n_tile][ia].mean(axis=0), xy[:n_tile][ib].mean(axis=0)
            xy[:n_tile][ia] += cb - ca
            xy[:n_tile][ib] += ca - cb
    fixed = np.full((len(xy), 2), np.nan)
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

    endpoint_factor = (
        pd.read_csv(os.path.join(config_dir, ATLAS_ENDPOINT_FACTORS_FILE))
        .set_index("endpoint")["factor"]
        .to_dict()
    )
    footprint = (
        pd.read_csv(os.path.join(config_dir, ATLAS_FOOTPRINT_FILE))
        .set_index("model_id")["steps"]
        .to_dict()
    )
    tiles, members, tile_aff = build_tiles(
        aff,
        tiers,
        cats,
        ATLAS_REDUNDANCY_AFFINITY,
        ATLAS_TIER_WEIGHTS,
        footprint=footprint,
        endpoint_factor=endpoint_factor,
        damping=ATLAS_MODEL_DAMPING,
        gain=ATLAS_FOOTPRINT_GAIN,
        tile_cap=ATLAS_TILE_CAP,
    )
    layout, grid, cells = atlas_layout(tiles, tile_aff)
    tiles["cells"] = cells
    tiles.round(4).to_csv(os.path.join(output_dir, "20_tiles.csv"), index=False)
    members.round(4).to_csv(
        os.path.join(output_dir, "20_tile_members.csv"), index=False
    )
    mixed = tiles[tiles["mixed"]]
    print(
        f"{len(members)} columns -> {len(tiles)} tiles, weight {tiles['weight'].sum():.1f}, "
        f"{int(tiles['cells'].sum())} cells; {len(mixed)} tiles hold columns of more than one province:"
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

    layout.to_csv(os.path.join(output_dir, "20_atlas_layout.csv"), index=False)
    print(
        f"atlas layout: grid {grid}x{grid}, {len(layout)} cells used of {grid * grid}"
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
