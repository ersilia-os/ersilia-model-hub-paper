"""Step 22 — the endpoints atlas drawn as a map: the base map and one terrain per molecule.

Rebuilds the step-20 territory layout as a map: every country and province becomes a smoothed,
noise-perturbed territory on a fine raster so that borders wind like real ones, borders are traced
once per pair of neighbours, and names are set along each territory's main axis
(``src/atlas_geography.py``). The sheet follows the molecular-map session's style: white-cased
dash-dot country borders, dotted provinces, spaced-capital names, hatched out-of-bounds cells, a
double neat line with graticule ticks (``src/plots_atlas_terrain.py``).

**Tiles.** Inside a province every tile (a cluster of near-duplicate endpoint columns, step 20) is an
organic region whose area is proportional to its weight: the province's pixels are divided among its tiles
by an area-weighted Voronoi diagram around the tiles' grid positions. A molecule's value in a tile is the
mean percentile of the tile's columns (step 21), and its hill is flat over the tile and falls off outside it
(``src/atlas_terrain.py``: soft maximum of the hills and pits, as before).

Chemical space is one more country, laid out in step 20 in the middle of the map. Its cells (``chem:som:<i>``)
are the lattice of a self-organizing map of the 2D projections (step 21, ``src/atlas_som.py``) and carry a
value per molecule like any tile: the share of the library farther from the cell than the molecule is.

    python 20_endpoint_atlas_layout.py && python 21_molecule_atlas_maps.py
    python 22_atlas_terrain_maps.py [--names Ciprofloxacin ...] [--all] [--mode percentile|relative|both] [--tiles]

Border noise and tile seeds are seeded with ``RANDOM_SEED``.

Outputs (output/22_atlas_terrain_maps/)
    22_geography.json      border polylines, name placements and tile outlines (cell units), for other renderers
    png/, pdf/, figure_cells.json   the base map and colour keys (PNG + PDF), and per molecule
                           22_terrain_<mode>_<ChEMBL id> (PNG only)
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
    terrain_field_tiles,
    tile_kernels,
)
from default import (  # noqa: E402
    ATLAS_CHEM_COUNTRY,
    ATLAS_CHEM_LATTICE,
    ATLAS_CHEM_PROVINCES,
    ATLAS_CHEM_SIGMA,
    ATLAS_GEO_RES,
    ATLAS_TERRAIN_SOFT_P,
    ATLAS_TERRAIN_SOFT_SIGMA,
    RANDOM_SEED,
)
from plots_atlas import category_colors  # noqa: E402
from plots_atlas_terrain import BaseMapPlot, TerrainKeyPlot, TerrainMapPlot  # noqa: E402
from plotting_utils import merge_figure_cells  # noqa: E402

atlas_dir = os.path.join(root, "..", "output", "20_endpoint_atlas_layout")
molecule_dir = os.path.join(root, "..", "output", "21_molecule_atlas_maps")
output_dir = os.path.join(root, "..", "output", "22_atlas_terrain_maps")
os.makedirs(output_dir, exist_ok=True)


REVIEW = ["Ciprofloxacin", "Chloroquine", "Albendazole", "Fluconazole"]
FIT_STRIDE = 4  # the global stretch is fitted on every 4th pixel of the raster (4x4 fewer pixels)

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


def terrain_maps(geo, colors):
    """Draw the selected molecules in the requested value modes; returns {name: cells}."""
    pct = pd.read_csv(os.path.join(molecule_dir, "21_percentiles.csv"), index_col=0)
    mols = pd.read_csv(os.path.join(molecule_dir, "21_molecules.csv")).set_index("key")
    pct = pct.loc[mols.index].reindex(columns=geo["tile_names"])
    # Hill of every tile, once: at full resolution for the maps and on a coarse raster for the stretch.
    label = geo["label_tile"]
    # Chemical space cells are lattice points of a SOM, smaller than a tile: a narrower hill keeps their structure.
    sigma = np.array(
        [ATLAS_CHEM_SIGMA if t.startswith("chem:") else ATLAS_TERRAIN_SOFT_SIGMA for t in geo["tile_names"]]
    )
    kernels = tile_kernels(label, geo["res"], sigma, ATLAS_TERRAIN_SOFT_P)
    coarse = label[::FIT_STRIDE, ::FIT_STRIDE]
    coarse_kernels = tile_kernels(coarse, geo["res"] / FIT_STRIDE, sigma, ATLAS_TERRAIN_SOFT_P)

    def make_field(values, mode, fine=True):
        k, shape = (kernels, label.shape) if fine else (coarse_kernels, coarse.shape)
        return terrain_field_tiles(
            k, values.to_numpy(float), shape, NEUTRAL[mode], ATLAS_TERRAIN_SOFT_P
        )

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
                make_field(vals.loc[k], mode, fine=False).ravel()
                for k in vals.index
            ]
        )
        centre, scale = fit_stretch(pooled)
        print(f"{mode}: stretch centre {centre:.3f}, scale {scale:.3f}")
        stretches[mode] = {"centre": centre, "scale": scale}
        for key, m in sel.iterrows():
            field = make_field(vals.loc[key], mode)
            t = stretch(field, centre, scale)
            plot = TerrainMapPlot(
                geo,
                t,
                relief_rgb(t, geo["res"]),
                f"22_terrain_{mode}_{m['chembl_id']}",
                colors=colors,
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
        keyplot = TerrainKeyPlot(low, high, f"22_terrain_key_{mode}")
        keyplot.save(output_dir)
        footprints[keyplot.name] = list(keyplot.cells)
    with open(os.path.join(output_dir, "22_terrain_params.json"), "w") as f:
        json.dump(
            {
                "method": "soft, tile hills",
                "sigma": ATLAS_TERRAIN_SOFT_SIGMA,
                "sigma_chemical_space": ATLAS_CHEM_SIGMA,
                "p": ATLAS_TERRAIN_SOFT_P,
                "neutral": NEUTRAL,
                "stretch": stretches,
            },
            f,
            indent=1,
        )
    return footprints


def main():
    layout = pd.read_csv(os.path.join(atlas_dir, "20_atlas_layout.csv"))
    tiles = pd.read_csv(os.path.join(atlas_dir, "20_tiles.csv"))
    weights = dict(zip(tiles["tile"], tiles["weight"]))
    weights.update({t: 1.0 for t in layout["tile"] if t.startswith("chem:")})
    lattices = {
        (ATLAS_CHEM_COUNTRY, province): [
            f"chem:{model}:{i}" for i in range(ATLAS_CHEM_LATTICE**2)
        ]
        for province, model in ATLAS_CHEM_PROVINCES
    }
    grid = int(layout[["row", "col"]].to_numpy().max()) + 1
    shape = (grid, grid)
    colors = category_colors(layout)
    geo = build_geography(
        layout, shape, weights=weights, lattices=lattices, res=ATLAS_GEO_RES, seed=RANDOM_SEED
    )
    n_paths = sum(len(b["paths"]) for b in geo["borders"])
    print(
        f"{len(geo['countries'])} countries, {len(geo['provinces'])} provinces, "
        f"{len(geo['borders'])} borders ({n_paths} polylines), {len(geo['names'])} names"
    )

    keep = {
        k: geo[k] for k in ("countries", "provinces", "borders", "names", "res", "shape", "sea")
    }
    keep["tiles"] = {k: geo["tiles"][k] for k in ("centres", "owner", "province", "polys")}
    # For the interactive page: empty cells, and the province raster at 10 px per cell as one
    # base-36 character per pixel (index into ``provinces``), row by row.
    keep["empty"] = [[int(r), int(c)] for r, c in zip(*np.nonzero(geo["empty"]))]
    lab = geo["label_province"]
    n_rows, n_cols = shape[0] * 10, shape[1] * 10
    iy = ((np.arange(n_rows) + 0.5) / n_rows * lab.shape[0]).astype(int)
    ix = ((np.arange(n_cols) + 0.5) / n_cols * lab.shape[1]).astype(int)
    coarse = lab[np.ix_(iy, ix)]
    keep["label_raster"] = "".join(
        np.base_repr(int(v), 36).lower() for v in coarse.ravel()
    )
    keep["label_raster_shape"] = [n_rows, n_cols]
    with open(os.path.join(output_dir, "22_geography.json"), "w") as f:
        json.dump(keep, f, separators=(",", ":"))

    plot = BaseMapPlot(geo, colors)
    plot.save(output_dir)
    footprints = {plot.name: list(plot.cells)}
    footprints.update(terrain_maps(geo, colors))
    merge_figure_cells(output_dir, footprints)


if __name__ == "__main__":
    main()
