"""Step 19 — the endpoints atlas drawn as a map (base map first; terrain per molecule comes next).

Rebuilds the step-17 territory layout as a map: every country and province becomes a smoothed,
noise-perturbed territory on a fine raster so that borders wind like real ones, borders are traced
once per pair of neighbours, and names are set along each territory's main axis
(``src/atlas_geography.py``). The sheet follows the molecular-map session's style: white-cased
dash-dot country borders, dotted provinces, spaced-capital names, hatched out-of-bounds cells, a
double neat line with graticule ticks (``src/plots_atlas_terrain.py``).

Layout: ``ATLAS_MOLECULE_LAYOUT`` from ``src/default.py``. Border noise is seeded with ``RANDOM_SEED``.

    python 17_molecule_atlas_map.py && python 18_molecule_atlas_maps.py
    python 19_atlas_terrain_maps.py [--names Ciprofloxacin ...] [--all] [--mode percentile|relative|both] [--tiles]

Outputs (output/19_atlas_terrain_maps/)
    19_geography.json      border polylines and name placements (cell units), for other renderers
    png/, pdf/, figure_cells.json   the base map and colour keys (PNG + PDF), and per molecule
                           19_terrain_<mode>_<ChEMBL id> (PNG only)
"""

import argparse
import json
import os
import sys

import numpy as np
import pandas as pd

root = os.path.dirname(os.path.abspath(__file__))
sys.path.append(os.path.join(root, "..", "src"))

from atlas_geography import build_geography  # noqa: E402
from atlas_terrain import (  # noqa: E402
    fit_stretch,
    relief_rgb,
    stretch,
    terrain_field,
    terrain_field_soft,
)
from default import (  # noqa: E402
    ATLAS_MOLECULE_LAYOUT,
    ATLAS_TERRAIN_METHOD,
    ATLAS_TERRAIN_SIGMA,
    ATLAS_TERRAIN_SOFT_P,
    ATLAS_TERRAIN_SOFT_SIGMA,
    RANDOM_SEED,
)
from plots_atlas import category_colors  # noqa: E402
from plots_atlas_terrain import BaseMapPlot, TerrainKeyPlot, TerrainMapPlot  # noqa: E402
from plotting_utils import merge_figure_cells  # noqa: E402

atlas_dir = os.path.join(root, "..", "output", "17_molecule_atlas_maps")
molecule_dir = os.path.join(root, "..", "output", "18_molecule_atlas_maps")
output_dir = os.path.join(root, "..", "output", "19_atlas_terrain_maps")
os.makedirs(output_dir, exist_ok=True)


REVIEW = ["Ciprofloxacin", "Chloroquine", "Albendazole", "Fluconazole"]
FIT_RES = 16  # coarse raster used only to fit the global stretch

parser = argparse.ArgumentParser()
parser.add_argument(
    "--names",
    nargs="*",
    default=REVIEW,
    help="Molecule names to draw (default: review set).",
)
parser.add_argument(
    "--all",
    action="store_true",
    help="Draw every molecule in config/atlas_molecules.csv.",
)
parser.add_argument(
    "--mode", choices=["percentile", "relative", "both"], default="both"
)
parser.add_argument(
    "--tiles",
    action="store_true",
    help="Draw the irregular endpoint tiles as thin outlines over the terrain.",
)
args = parser.parse_args()


NEUTRAL = {"percentile": 0.5, "relative": 0.0}  # value drawn as flat ground, per mode


def make_field(layout, values, grid, res, mode):
    """Landscape of one molecule by ``ATLAS_TERRAIN_METHOD`` (see ``src/atlas_terrain.py``)."""
    if ATLAS_TERRAIN_METHOD == "soft":
        return terrain_field_soft(
            layout,
            values,
            grid,
            res,
            ATLAS_TERRAIN_SOFT_SIGMA,
            ATLAS_TERRAIN_SOFT_P,
            NEUTRAL[mode],
        )
    return terrain_field(layout, values, grid, res, ATLAS_TERRAIN_SIGMA)


def terrain_maps(layout, geo, grid):
    """Draw the selected molecules in the requested value modes; returns {name: cells}."""
    pct = pd.read_csv(os.path.join(molecule_dir, "18_percentiles.csv"), index_col=0)
    mols = pd.read_csv(os.path.join(molecule_dir, "18_molecules.csv")).set_index("key")
    pct = pct.loc[mols.index]
    sel = (
        mols
        if args.all
        else mols[mols["name"].str.title().isin([n.title() for n in args.names])]
    )
    missing = set(n.title() for n in args.names) - set(sel["name"].str.title())
    if missing and not args.all:
        print("not found:", sorted(missing))
    modes = {"percentile": pct, "relative": pct - pct.mean(axis=0)}
    if args.mode != "both":
        modes = {args.mode: modes[args.mode]}
    footprints = {}
    stretches = {}
    for mode, vals in modes.items():
        # One stretch for all molecules of a mode, fitted on a coarse raster of every molecule.
        pooled = np.concatenate(
            [
                make_field(layout, vals.loc[k], grid, FIT_RES, mode).ravel()
                for k in vals.index
            ]
        )
        centre, scale = fit_stretch(pooled)
        print(f"{mode}: stretch centre {centre:.3f}, scale {scale:.3f}")
        stretches[mode] = {"centre": centre, "scale": scale}
        for key, m in sel.iterrows():
            field = make_field(layout, vals.loc[key], grid, geo["res"], mode)
            t = stretch(field, centre, scale)
            plot = TerrainMapPlot(
                geo,
                t,
                relief_rgb(t, geo["res"]),
                f"19_terrain_{mode}_{m['chembl_id']}",
                colors=category_colors(layout),
                tiles=args.tiles,
            )
            plot.save(
                output_dir, pdf=False
            )  # PNG only: hundreds of maps (user, 2026-11-30)
            footprints[plot.name] = list(plot.cells)
        low, high = (
            ("low", "high")
            if mode == "percentile"
            else ("below average", "above average")
        )
        keyplot = TerrainKeyPlot(low, high, f"19_terrain_key_{mode}")
        keyplot.save(output_dir)
        footprints[keyplot.name] = list(keyplot.cells)
    with open(os.path.join(output_dir, "19_terrain_params.json"), "w") as f:
        json.dump(
            {
                "method": ATLAS_TERRAIN_METHOD,
                "sigma": ATLAS_TERRAIN_SOFT_SIGMA
                if ATLAS_TERRAIN_METHOD == "soft"
                else ATLAS_TERRAIN_SIGMA,
                "p": ATLAS_TERRAIN_SOFT_P,
                "neutral": NEUTRAL,
                "stretch": stretches,
            },
            f,
            indent=1,
        )
    return footprints


def main():
    layout = pd.read_csv(
        os.path.join(atlas_dir, f"17_layout_{ATLAS_MOLECULE_LAYOUT}.csv")
    )
    grid = int(layout[["row", "col"]].to_numpy().max()) + 1
    geo = build_geography(layout, grid, seed=RANDOM_SEED)
    n_paths = sum(len(b["paths"]) for b in geo["borders"])
    print(
        f"{len(geo['countries'])} countries, {len(geo['provinces'])} provinces, "
        f"{len(geo['borders'])} borders ({n_paths} polylines), {len(geo['names'])} names"
    )

    keep = {
        k: geo[k]
        for k in ("countries", "provinces", "borders", "names", "res", "grid", "tiles", "sea")
    }
    # For the interactive page: empty cells, and the province raster at 10 px per cell as one
    # base-36 character per pixel (index into ``provinces``), row by row.
    keep["empty"] = [[int(r), int(c)] for r, c in zip(*np.nonzero(geo["empty"]))]
    n_coarse = grid * 10
    idx = (
        (np.arange(n_coarse) + 0.5) / n_coarse * geo["label_province"].shape[0]
    ).astype(int)
    coarse = geo["label_province"][np.ix_(idx, idx)]
    keep["label_raster"] = "".join(
        np.base_repr(int(v), 36).lower() for v in coarse.ravel()
    )
    keep["label_raster_n"] = n_coarse
    with open(os.path.join(output_dir, "19_geography.json"), "w") as f:
        json.dump(keep, f, separators=(",", ":"))

    plot = BaseMapPlot(geo, category_colors(layout))
    plot.save(output_dir)
    footprints = {plot.name: list(plot.cells)}
    footprints.update(terrain_maps(layout, geo, grid))
    merge_figure_cells(output_dir, footprints)


if __name__ == "__main__":
    main()
