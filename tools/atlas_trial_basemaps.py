"""Part A3 (trial) — draw the atlas base map, with tile outlines, under each alternative weight scheme.

Rebuilds the step-17 layout (same affinity, tiers, clusters and territory layout code) with the tile weights of
a scheme from ``atlas_weight_schemes.py``, then the step-19 geography and the tinted base map with the tile
outlines, into ``tmp/19_trials/A_weights/<scheme>/``. S0 must reproduce ``20_atlas_layout.csv``: that is
checked first. Nothing canonical is written.

    python tools/atlas_trial_basemaps.py [--schemes S0 S4 ...]
"""

import argparse
import importlib.util
import os
import sys

import pandas as pd

root = os.path.dirname(os.path.abspath(__file__))
sys.path.append(os.path.join(root, "..", "src"))
sys.path.append(root)

from atlas_geography import build_geography  # noqa: E402
from atlas_tiles import build_tiles  # noqa: E402
from atlas_weight_evidence import atlas_dir, load_evidence, out_dir  # noqa: E402
from atlas_weight_schemes import column_multipliers, scheme_tiles  # noqa: E402
from default import (  # noqa: E402
    ATLAS_CATEGORIES_FILE,
    ATLAS_CHEM_COUNTRY,
    ATLAS_CHEM_LATTICE,
    ATLAS_CHEM_PROVINCES,
    ATLAS_CORRELATIONS_FILE,
    ATLAS_GEO_RES,
    ATLAS_REDUNDANCY_AFFINITY,
    ATLAS_TIER_WEIGHTS,
    ATLAS_TIERS_FILE,
    RANDOM_SEED,
)
from eval_atlas_layout import assign_categories, load_tail_affinity  # noqa: E402
from plots_atlas import category_colors  # noqa: E402
from plots_atlas_terrain import draw_sheet, sheet_cells  # noqa: E402
from plotting_base import BasePlot  # noqa: E402

spec = importlib.util.spec_from_file_location("step17", os.path.join(root, "..", "scripts", "20_endpoint_atlas_layout.py"))
step17 = importlib.util.module_from_spec(spec)
spec.loader.exec_module(step17)

parser = argparse.ArgumentParser()
parser.add_argument("--schemes", nargs="*", default=["S0", "S1", "S2", "S3", "S4"])
args = parser.parse_args()


class TileMapPlot(BasePlot):
    """Tinted territories with the tile outlines drawn on top."""

    def __init__(self, geo, tint, name):
        BasePlot.__init__(self, ax=None, cells=sheet_cells(geo))
        self.name = name
        draw_sheet(self.ax, geo, tint, tiles=True)


# Proposals run through ``build_tiles`` itself: damping, footprint gain, tile cap (share of the summed weight).
PROPOSALS = {
    "S5": {"damping": 0.25, "gain": 0.25, "tile_cap": 0.005},
    "S6": {"damping": 0.5, "gain": 0.25, "tile_cap": 0.005},
}


def main():
    cfg = os.path.join(root, "..", "config")
    aff, info = load_tail_affinity(os.path.join(root, "..", "data", "raw", ATLAS_CORRELATIONS_FILE), step17.TAIL_K)
    cats = assign_categories(info, pd.read_csv(os.path.join(cfg, ATLAS_CATEGORIES_FILE)))
    tiers = pd.read_csv(os.path.join(cfg, ATLAS_TIERS_FILE))
    tiles0, _, tile_aff = build_tiles(aff, tiers, cats, ATLAS_REDUNDANCY_AFFINITY, ATLAS_TIER_WEIGHTS)
    mem = pd.read_csv(os.path.join(atlas_dir, "20_tile_members.csv")).set_index("endpoint")
    ev = load_evidence()
    mult = column_multipliers(ev)
    fp = pd.read_csv(os.path.join(cfg, "atlas_model_footprint.csv")).set_index("model_id")["steps"].to_dict()
    stored = pd.read_csv(os.path.join(atlas_dir, "20_atlas_layout.csv"))
    lattices = {
        (ATLAS_CHEM_COUNTRY, p): [f"chem:{m}:{i}" for i in range(ATLAS_CHEM_LATTICE**2)] for p, m in ATLAS_CHEM_PROVINCES
    }
    total = int(pd.read_csv(os.path.join(atlas_dir, "20_tiles.csv"))["cells"].sum())
    for s in args.schemes:
        sd = os.path.join(out_dir, s)
        os.makedirs(sd, exist_ok=True)
        tiles = tiles0.copy()
        # Same summed weight as the current atlas, so the grid (and the fixed Chemical space area) stay comparable.
        if s in PROPOSALS:  # the real step-17 code path (``build_tiles`` with its new arguments)
            new, _, _ = build_tiles(aff, tiers, cats, ATLAS_REDUNDANCY_AFFINITY, ATLAS_TIER_WEIGHTS, footprint=fp, **PROPOSALS[s])
            tiles["weight"] = tiles["tile"].map(new.set_index("tile")["weight"]).to_numpy()
        else:
            st = scheme_tiles(mem, ev, mult, s, total).set_index("tile")
            tiles["weight"] = tiles["tile"].map(st["weight"]).to_numpy()
        tiles["weight"] *= tiles0["weight"].sum() / tiles["weight"].sum()
        layout, grid, cells = step17.atlas_layout(tiles, tile_aff)
        tiles["cells"] = cells
        layout.to_csv(os.path.join(sd, "layout.csv"), index=False)
        tiles.to_csv(os.path.join(sd, "tiles.csv"), index=False)
        if s == "S0":
            same = layout[["tile", "row", "col"]].reset_index(drop=True).equals(stored[["tile", "row", "col"]].reset_index(drop=True))
            print(f"S0 layout identical to 20_atlas_layout.csv: {same}")
        colors = category_colors(layout)
        weights = dict(zip(tiles["tile"], tiles["weight"]))
        weights.update({t: 1.0 for t in layout["tile"] if t.startswith("chem:")})
        geo = build_geography(layout, (grid, grid), weights=weights, lattices=lattices, res=ATLAS_GEO_RES, seed=RANDOM_SEED)
        TileMapPlot(geo, colors, f"A3_tilemap_{s}").save(sd, pdf=False)
        print(f"{s}: grid {grid}, {len(tiles)} tiles, max tile {int(tiles['cells'].max())} cells -> {sd}")


if __name__ == "__main__":
    main()
