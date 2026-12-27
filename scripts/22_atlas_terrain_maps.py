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
    python 22_atlas_terrain_maps.py [--names Ciprofloxacin ...] [--all] [--mode percentile|relative|both] [--tiles] [--out DIR]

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

from atlas_geography import atlas_geography  # noqa: E402
from atlas_terrain import (  # noqa: E402
    TERRAIN_CMAP,
    fit_stretch,
    relief_rgb,
    stretch,
    terrain_field_average,
    terrain_field_tiles,
    tile_kernels,
)
from atlas_tiles import check_layout_fingerprint, layout_fingerprint  # noqa: E402
from default import (  # noqa: E402
    ATLAS_CHEM_COUNTRY,
    ATLAS_CHEM_SIGMA,
    ATLAS_TERRAIN_ADAPT,
    ATLAS_TERRAIN_AVG_SIGMA,
    ATLAS_TERRAIN_CAP,
    ATLAS_TERRAIN_SMOOTH,
    ATLAS_TERRAIN_SOFT_P,
    ATLAS_TERRAIN_SOFT_SIGMA,
    ATLAS_TERRAIN_SURFACE,
)
from plots_atlas import category_colors  # noqa: E402
from plots_atlas_terrain import BaseMapPlot, TerrainKeyPlot, TerrainMapPlot  # noqa: E402
from plotting_utils import merge_figure_cells  # noqa: E402

atlas_dir = os.path.join(root, "..", "output", "20_endpoint_atlas_layout")
molecule_dir = os.path.join(root, "..", "output", "21_molecule_atlas_maps")
output_dir = os.path.join(root, "..", "output", "22_atlas_terrain_maps")
os.makedirs(output_dir, exist_ok=True)


REVIEW = ["Ciprofloxacin", "Chloroquine", "Albendazole", "Fluconazole"]
# Trial casings under the borders of the terrain maps (see BORDER_DEFAULT in src/plots_atlas_terrain.py).
BORDER_TRIALS = {
    "thin": {"prov_casing_lw": 0.9, "prov_casing_alpha": 0.8, "cty_casing": 0.15},
    "soft": {
        "prov_casing_lw": 1.0,
        "prov_casing_alpha": 0.45,
        "cty_casing": 0.16,
        "cty_casing_alpha": 0.75,
    },
    "faint": {"prov_casing_lw": 0.0, "cty_casing": 0.10, "cty_casing_alpha": 0.55},
}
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
parser.add_argument(
    "--raw",
    action="store_true",
    help="Unsmoothed maps: every tile in the colour of its own value, with tile outlines, no hills, relief or contours "
    "(files 22_tiles_<mode>_<molecule>.png).",
)
parser.add_argument(
    "--surface",
    choices=["current", "capped", "adaptive", "average"],
    default=ATLAS_TERRAIN_SURFACE,
    help="Surface (default ATLAS_TERRAIN_SURFACE, average since 2026-12-16; adaptive until then): capped = overlapping hills cannot exceed the highest nearby tile; "
    "adaptive = capped plus a hill width that follows the tile size (smoother over big tiles, sharper over small ones); current = the plain p-norm of 2026-12-01; "
    "average = province-bounded Gaussian average of the tile values, width --avg-sigma.",
)
parser.add_argument(
    "--avg-sigma",
    type=float,
    default=ATLAS_TERRAIN_AVG_SIGMA,
    help="Width in grid cells of --surface average (Chemical space keeps ATLAS_CHEM_SIGMA).",
)
parser.add_argument(
    "--border",
    choices=sorted(BORDER_TRIALS),
    default=None,
    help="Trial border casing for the terrain maps (appearance pass, 2026-12-03); default keeps the Dec 1 look.",
)
parser.add_argument(
    "--molecule-dir",
    default=None,
    help="Folder with 21_percentiles.csv and 21_molecules.csv instead of output/21_molecule_atlas_maps (trials).",
)
parser.add_argument(
    "--export-arrays",
    action="store_true",
    help="Also save the stretched field and lit colours of the selected molecules, every 2nd pixel, to "
    "22_terrain_arrays_<mode>.npz (input of step 27's compound panel).",
)
parser.add_argument(
    "--out",
    default=None,
    help="Write to this folder instead of output/22_atlas_terrain_maps (e.g. tmp/22_trials for trials).",
)
args = parser.parse_args()
if args.out:
    output_dir = os.path.abspath(args.out)
    os.makedirs(output_dir, exist_ok=True)
if args.molecule_dir:
    molecule_dir = os.path.abspath(args.molecule_dir)


NEUTRAL = {"percentile": 0.5, "relative": 0.0}  # value drawn as flat ground, per mode
# Modes coloured on a fixed scale, with no fitted stretch: in percentile mode the palette runs from the 0th to
# the 100th percentile of the reference library, so a colour means the same library percentile on every map
# (user decision 2026-12-08; until then a logistic stretch fitted on the example molecules set the contrast).
FIXED_SCALE = {"percentile"}


def colour_scale(field, mode, centre, scale):
    """Field value -> palette position in [0, 1]: fixed for FIXED_SCALE modes, else the fitted stretch."""
    if mode in FIXED_SCALE:
        return np.clip(field, 0.0, 1.0)
    return stretch(field, centre, scale)


def terrain_maps(geo, colors):
    """Draw the selected molecules in the requested value modes; returns {name: cells}."""
    check_layout_fingerprint(atlas_dir, molecule_dir)
    pct = pd.read_csv(os.path.join(molecule_dir, "21_percentiles.csv"), index_col=0)
    mols = pd.read_csv(os.path.join(molecule_dir, "21_molecules.csv")).set_index("key")
    pct = pct.loc[mols.index].reindex(columns=geo["tile_names"])
    # Hill of every tile, once: at full resolution for the maps and on a coarse raster for the stretch.
    label = geo["label_tile"]
    # Chemical space cells are lattice points of a SOM, smaller than a tile: a narrower hill keeps their structure.
    sigma = np.array(
        [
            ATLAS_CHEM_SIGMA if t.startswith("chem:") else ATLAS_TERRAIN_SOFT_SIGMA
            for t in geo["tile_names"]
        ]
    )
    if args.surface == "adaptive":
        # Hill width follows the tile's equivalent diameter: small tiles (dense detail) stay sharp,
        # large ones roll smoothly; Chemical space keeps its own width.
        area = (
            np.bincount(label[label >= 0].ravel(), minlength=len(sigma))
            / geo["res"] ** 2
        )
        diameter = 2.0 * np.sqrt(np.maximum(area, 0.25) / np.pi)
        adaptive = np.clip(ATLAS_TERRAIN_ADAPT[0] * diameter, *ATLAS_TERRAIN_ADAPT[1:])
        sigma = np.where(
            [t.startswith("chem:") for t in geo["tile_names"]], sigma, adaptive
        )
    coarse = label[::FIT_STRIDE, ::FIT_STRIDE]
    if args.surface != "average":
        kernels = tile_kernels(label, geo["res"], sigma, ATLAS_TERRAIN_SOFT_P)
        coarse_kernels = tile_kernels(
            coarse, geo["res"] / FIT_STRIDE, sigma, ATLAS_TERRAIN_SOFT_P
        )

    if args.surface == "average":
        prov_sigma = np.array(
            [
                ATLAS_CHEM_SIGMA if c == ATLAS_CHEM_COUNTRY else args.avg_sigma
                for c, _ in geo["provinces"]
            ]
        )
        label_prov = geo["label_province"]

    def make_field(values, mode, fine=True):
        if args.surface == "average":
            if fine:
                lt, lp, r, st = label, label_prov, geo["res"], 4
            else:
                lt, lp = coarse, label_prov[::FIT_STRIDE, ::FIT_STRIDE]
                r, st = geo["res"] / FIT_STRIDE, 1
            return terrain_field_average(
                lt, lp, values.to_numpy(float), r, prov_sigma, NEUTRAL[mode], stride=st
            )
        k, shape = (kernels, label.shape) if fine else (coarse_kernels, coarse.shape)
        capped = args.surface != "current"
        return terrain_field_tiles(
            k,
            values.to_numpy(float),
            shape,
            NEUTRAL[mode],
            ATLAS_TERRAIN_SOFT_P,
            cap=ATLAS_TERRAIN_CAP if capped else None,
            smooth_px=ATLAS_TERRAIN_SMOOTH
            * (geo["res"] if fine else geo["res"] / FIT_STRIDE),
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
    arrays = {}
    for mode, vals in modes.items():
        # One stretch for all molecules of a mode, fitted on a coarse raster of every molecule
        # (relative mode only; percentile mode is on the fixed library scale).
        centre = scale = None
        if not args.raw and mode not in FIXED_SCALE:
            pooled = np.concatenate(
                [make_field(vals.loc[k], mode, fine=False).ravel() for k in vals.index]
            )
            centre, scale = fit_stretch(pooled)
            print(f"{mode}: stretch centre {centre:.3f}, scale {scale:.3f}")
            stretches[mode] = {"centre": centre, "scale": scale}
        if args.raw:
            # Unsmoothed: each pixel takes the value of its tile (neutral where a tile has none), own stretch.
            def raw_field(values, step=1):
                v = np.where(
                    np.isfinite(values.to_numpy(float)),
                    values.to_numpy(float),
                    NEUTRAL[mode],
                )
                lab = label[::step, ::step]
                return np.where(lab >= 0, v[np.clip(lab, 0, None)], NEUTRAL[mode])

            if mode not in FIXED_SCALE:
                pooled = np.concatenate(
                    [raw_field(vals.loc[k], FIT_STRIDE).ravel() for k in vals.index]
                )
                centre, scale = fit_stretch(pooled)
                print(
                    f"{mode} (unsmoothed): stretch centre {centre:.3f}, scale {scale:.3f}"
                )
        for key, m in sel.iterrows():
            if args.raw:
                t = colour_scale(raw_field(vals.loc[key]), mode, centre, scale)
                TerrainMapPlot(
                    geo,
                    t,
                    TERRAIN_CMAP(t)[..., :3],
                    f"22_tiles_{mode}_{m['chembl_id']}",
                    colors=colors,
                    tiles=True,
                    border=BORDER_TRIALS.get(args.border),
                    flat=True,
                ).save(output_dir, pdf=False)
                continue
            field = make_field(vals.loc[key], mode)
            t = colour_scale(field, mode, centre, scale)
            rgb = relief_rgb(t, geo["res"])
            if args.export_arrays:
                arrays[f"{m['chembl_id']}_t"] = t[::2, ::2].astype(np.float32)
                arrays[f"{m['chembl_id']}_rgb"] = (rgb[::2, ::2] * 255).astype(np.uint8)
            plot = TerrainMapPlot(
                geo,
                t,
                rgb,
                f"22_terrain_{mode}_{m['chembl_id']}",
                colors=colors,
                tiles=args.tiles,
                border=BORDER_TRIALS.get(args.border),
            )
            plot.save(
                output_dir, pdf=False
            )  # PNG only: hundreds of maps (user, 2026-11-30)
            footprints[plot.name] = list(plot.cells)
        low, high = (
            ("0", "100") if mode == "percentile" else ("below average", "above average")
        )
        if arrays:
            np.savez_compressed(
                os.path.join(output_dir, f"22_terrain_arrays_{mode}.npz"), **arrays
            )
            arrays = {}
        keyplot = TerrainKeyPlot(low, high, f"22_terrain_key_{mode}")
        keyplot.save(output_dir)
        footprints[keyplot.name] = list(keyplot.cells)
    with open(os.path.join(output_dir, "22_terrain_params.json"), "w") as f:
        json.dump(
            {
                "layout": layout_fingerprint(atlas_dir),
                "method": "soft, tile hills",
                "sigma": ATLAS_TERRAIN_SOFT_SIGMA,
                "sigma_chemical_space": ATLAS_CHEM_SIGMA,
                "p": ATLAS_TERRAIN_SOFT_P,
                "surface": args.surface,
                "cap": ATLAS_TERRAIN_CAP,
                "smooth": ATLAS_TERRAIN_SMOOTH,
                "neutral": NEUTRAL,
                "stretch": stretches,
                "fixed_scale": sorted(FIXED_SCALE),
            },
            f,
            indent=1,
        )
    return footprints


def main():
    layout = pd.read_csv(os.path.join(atlas_dir, "20_atlas_layout.csv"))
    tiles = pd.read_csv(os.path.join(atlas_dir, "20_tiles.csv"))
    shape = (
        int(
            np.ceil(
                (layout[["row", "col"]].max(axis=1) + layout.get("size", 1.0)).max()
            )
        ),
    ) * 2
    colors = category_colors(layout)
    geo = atlas_geography(layout, tiles)
    n_paths = sum(len(b["paths"]) for b in geo["borders"])
    print(
        f"{len(geo['countries'])} countries, {len(geo['provinces'])} provinces, "
        f"{len(geo['borders'])} borders ({n_paths} polylines), {len(geo['names'])} names"
    )

    keep = {
        k: geo[k]
        for k in ("countries", "provinces", "borders", "names", "res", "shape", "sea")
    }
    keep["tiles"] = {
        k: geo["tiles"][k]
        for k in (
            "centres",
            "owner",
            "province",
            "polys",
            "lattice_polys",
            "lattice_province",
        )
    }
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
