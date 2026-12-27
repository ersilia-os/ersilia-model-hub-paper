"""Build ``config/atlas_territory_reference_v2.csv``: the territory reference of the endpoint atlas from province anchors.

Why (user decision 2026-12-16): step 20 grows every province from its cells on a reference map until it has its
current area. Grown from the 2026-12-14 map, whose areas no longer matched the size rule, Antifungal became a thin
needle reaching Chemical space, Metabolism and clearance a pinched spike, and Mycobacteria split in two. This tool
draws a new reference with today's areas, so step 20 hardly needs to grow anything.

Method: each province has an anchor point (``config/atlas_province_anchors.csv``), placed where the province was on
the 2026-12-14 map. Chemical space keeps its cells of that map (``config/atlas_territory_reference.csv``). Every other
cell goes to a province by a capacity-constrained Voronoi partition: the Hungarian assignment of exactly each
province's area in cells to the cells nearest its anchor (squared distance), then ``LLOYD_ITERS`` damped re-centrings
(each anchor moves ``LLOYD_DAMP`` of the way to the centre of its cells, and the assignment is redone). Deterministic.

Areas come from the current step 20 layout (``output/20_endpoint_atlas_layout/20_atlas_layout.csv``): a province's
sub-cells divided by the sub-cells per cell, rounded by largest remainder to fill the grid. Areas do not depend on the
reference, so any step 20 run gives the right ones; re-run step 20 after this tool.

The tool stops if the result is not valid: every cell owned once, every province at its area, Chemical space unchanged,
and every province and country one 4-connected piece.

usage: python tools/build_atlas_territory_reference.py
"""

import os
import sys

import numpy as np
import pandas as pd
from scipy.ndimage import label
from scipy.optimize import linear_sum_assignment

root = os.path.dirname(os.path.abspath(__file__))
sys.path.append(os.path.join(root, "..", "src"))

from default import (
    ATLAS_CHEM_COUNTRY,
    ATLAS_GRID,
    ATLAS_GRID_SUBDIV,
)

config_dir = os.path.join(root, "..", "config")
layout_file = os.path.join(
    root, "..", "output", "20_endpoint_atlas_layout", "20_atlas_layout.csv"
)
anchors_file = os.path.join(config_dir, "atlas_province_anchors.csv")
old_reference_file = os.path.join(config_dir, "atlas_territory_reference.csv")
out_file = os.path.join(config_dir, "atlas_territory_reference_v2.csv")

LLOYD_ITERS = 8
LLOYD_DAMP = 0.5
HEADER = """# Territory reference of the endpoint atlas, v2 (user decision 2026-12-16): the country and province of every cell of
# the 38 x 38 map (row 0 = top), built by tools/build_atlas_territory_reference.py from the province anchors in
# config/atlas_province_anchors.csv (capacity-constrained Voronoi at each province's area, 8 damped re-centrings).
# Chemical space keeps its cells of the 2026-12-14 map (config/atlas_territory_reference.csv, kept). Step 20 starts
# every province from these cells. An empty province means the country itself.
"""


def key(country, province):
    """Province key used by step 20: ``country||province`` (empty province for a country-level region)."""
    return f"{country}||{'' if pd.isna(province) else province}"


def province_areas(layout, n_cells):
    """Cells per province from the step 20 layout, by largest remainder so that they sum to ``n_cells``."""
    sub = layout.groupby("key").size() / ATLAS_GRID_SUBDIV**2
    base = np.floor(sub).astype(int)
    short = n_cells - int(base.sum())
    if short < 0 or short > len(sub):
        raise ValueError(f"areas do not fit the grid ({int(base.sum())} of {n_cells})")
    order = (sub - base).sort_values(ascending=False, kind="stable").index
    base[order[:short]] += 1
    return base


def capacity_voronoi(keys, counts, cells, anchors):
    """Exact-area assignment of ``cells`` to provinces around their anchors, with damped re-centrings."""
    seeds = {k: np.asarray(anchors[k], float) for k in keys}
    slots = np.repeat(np.arange(len(keys)), [counts[k] for k in keys])
    for _ in range(LLOYD_ITERS + 1):
        dist = np.stack([((cells - seeds[k]) ** 2).sum(axis=1) for k in keys])
        rows, cols = linear_sum_assignment(dist[slots])
        owner = slots[rows]
        for i, k in enumerate(keys):
            centre = cells[cols[owner == i]].mean(axis=0)
            seeds[k] = (1 - LLOYD_DAMP) * seeds[k] + LLOYD_DAMP * centre
    return {k: cells[cols[owner == i]] for i, k in enumerate(keys)}


def one_piece(mask):
    """True if ``mask`` is a single 4-connected region."""
    return label(mask)[1] == 1


def main():
    layout = pd.read_csv(layout_file)
    layout["key"] = [key(c, p) for c, p in zip(layout["country"], layout["province"])]
    anchors = pd.read_csv(anchors_file, comment="#")
    anchors = {key(r.country, r.province): (r.row, r.col) for r in anchors.itertuples()}
    old = pd.read_csv(old_reference_file, comment="#")

    side = ATLAS_GRID
    grid = np.full((side, side), "", dtype=object)
    chem = old[old["country"] == ATLAS_CHEM_COUNTRY]
    for r in chem.itertuples():
        grid[r.row, r.col] = key(r.country, r.province)
    free = np.argwhere(grid == "")

    areas = province_areas(layout, side * side)
    chem_keys = sorted(
        k for k in areas.index if k.startswith(f"{ATLAS_CHEM_COUNTRY}||")
    )
    for k in chem_keys:
        if (grid == k).sum() != areas[k]:
            raise ValueError(
                f"{k}: {areas[k]} cells in the layout, {(grid == k).sum()} on the old map"
            )
    keys = sorted(k for k in areas.index if k not in chem_keys)
    missing = set(keys) - set(anchors)
    unused = set(anchors) - set(keys)
    if missing or unused:
        raise ValueError(
            f"anchors missing for {sorted(missing)}; anchors without a province {sorted(unused)}"
        )
    if sum(areas[k] for k in keys) != len(free):
        raise ValueError("province areas do not match the free cells")

    regions = capacity_voronoi(keys, {k: int(areas[k]) for k in keys}, free, anchors)
    for k, pc in regions.items():
        grid[pc[:, 0], pc[:, 1]] = k

    # Validation: the reference must be complete, exact and in one piece per province and per country.
    if (grid == "").any():
        raise ValueError("cells left without a province")
    for k in areas.index:
        if (grid == k).sum() != areas[k]:
            raise ValueError(f"{k}: area {(grid == k).sum()}, expected {areas[k]}")
        if not one_piece(grid == k):
            raise ValueError(f"{k} is not one piece")
    country = np.vectorize(lambda k: k.split("||")[0])(grid)
    for c in np.unique(country):
        if not one_piece(country == c):
            raise ValueError(f"country {c} is not one piece")
    changed = sum(
        (grid[r.row, r.col] != key(r.country, r.province)) for r in old.itertuples()
    )

    rows, cols = np.indices(grid.shape)
    out = pd.DataFrame(
        {
            "row": rows.ravel(),
            "col": cols.ravel(),
            "country": [k.split("||")[0] for k in grid.ravel()],
            "province": [k.split("||")[1] for k in grid.ravel()],
        }
    )
    with open(out_file, "w") as fh:
        fh.write(HEADER)
        out.to_csv(fh, index=False)
    print(
        f"wrote {out_file}: {len(keys)} provinces plus Chemical space, {changed} of {side * side} cells changed"
    )


if __name__ == "__main__":
    main()
