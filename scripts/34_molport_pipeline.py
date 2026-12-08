"""Step 34 - the MolPort selection pipeline as white atlas maps joined by bands, with the pipeline's tiles as dots.

A 2 x 6 cell panel (180 x 60 mm, the full page width) for the second half of the atlas figure: the step 26
selection tree (steps F1 to F6, datasets molport_data to molport_acdf) drawn as seven blank 21.6 mm atlas maps
joined by bands. A band's width follows the compounds its step keeps (log scale, ``MM_PER_DECADE`` in
``src/plots_molport_pipeline.py``); its colour is the atlas country of the step's models. No counts are printed.

On each map, one dot per atlas tile holding a column that step 26 filters on (84 tiles, 107 columns): the
dataset's mean MolPort percentile (the 38 eos19mt antibiotic classes share one dot at the centre of their tiles), turned so that high is favourable (directions signed off 2026-12-08, recorded
by step 26). Small and white at 0.5; larger and greener towards 1, larger and redder towards 0.

The model lists per step are a constant in ``src/plots_molport_pipeline.py`` that mirrors step 26.

Inputs
------
output/26_molport_recipes/26_tree_counts.csv        (compounds per dataset)
output/26_molport_recipes/26_tree_percentiles.csv   (mean MolPort percentile per dataset and column)
output/20_endpoint_atlas_layout/20_atlas_layout.csv, 20_tiles.csv, 20_tile_members.csv   (step 20: the
    geography, shared with steps 22 and 33, and the tile of each column)

Outputs
-------
output/34_molport_pipeline/png/34_molport_pipeline.png
output/34_molport_pipeline/pdf/34_molport_pipeline.pdf
output/34_molport_pipeline/figure_cells.json
output/34_molport_pipeline/cache/   (atlas geometry, rebuilt when step 20 changes)
"""

import hashlib
import json
import os
import sys

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

root = os.path.dirname(os.path.abspath(__file__))
sys.path.append(os.path.join(root, "..", "src"))

from atlas_geography import atlas_geography
from plots_atlas_circles import tile_anchors
from plots_molport_pipeline import (
    STEPS,
    MolportPipelinePlot,
    band_width,
    merged_anchors,
    tile_values,
)
from plotting_utils import merge_figure_cells

recipes_dir = os.path.join(root, "..", "output", "26_molport_recipes")
atlas_dir = os.path.join(root, "..", "output", "20_endpoint_atlas_layout")
output_dir = os.path.join(root, "..", "output", "34_molport_pipeline")
cache_dir = os.path.join(output_dir, "cache")
os.makedirs(output_dir, exist_ok=True)
os.makedirs(cache_dir, exist_ok=True)


def load_geometry():
    """Borders, province raster and tile anchors of the atlas, cached.

    Building the geography takes about a minute; the cache is keyed on the step 20 layout and tiles
    files, so it is rebuilt whenever step 20 changes.
    """
    inputs = [
        os.path.join(atlas_dir, f) for f in ("20_atlas_layout.csv", "20_tiles.csv")
    ]
    digest = hashlib.sha256()
    for path in inputs:
        with open(path, "rb") as f:
            digest.update(f.read())
    key = digest.hexdigest()[:16]
    meta_path = os.path.join(cache_dir, f"geometry_{key}.json")
    raster_path = os.path.join(cache_dir, f"geometry_{key}_provinces.npy")
    if os.path.exists(meta_path) and os.path.exists(raster_path):
        with open(meta_path) as f:
            meta = json.load(f)
        geo = {"shape": meta["shape"], "borders": meta["borders"]}
        geo["label_province"] = np.load(raster_path)
        return geo, {k: tuple(v) for k, v in meta["anchors"].items()}
    geo = atlas_geography(*(pd.read_csv(f) for f in inputs))
    anchors = tile_anchors(geo)
    meta = {
        "shape": list(geo["shape"]),
        "borders": [
            {"kind": b["kind"], "paths": [np.asarray(p).tolist() for p in b["paths"]]}
            for b in geo["borders"]
        ],
        "anchors": {k: [float(x) for x in v] for k, v in anchors.items()},
    }
    with open(meta_path, "w") as f:
        json.dump(meta, f)
    np.save(raster_path, np.asarray(geo["label_province"]))
    return geo, anchors


def _save_keeping_layout(plot, folder):
    """Save PNG + PDF without stylia's ``tight_layout``, which would undo the millimetre canvas (as in step 24)."""
    for sub, ext in (("png", ".png"), ("pdf", ".pdf")):
        os.makedirs(os.path.join(folder, sub), exist_ok=True)
        plot.fig.savefig(
            os.path.join(folder, sub, plot.name + ext), dpi=600, transparent=False
        )
    plt.close(plot.fig)


def main():
    geo, anchors = load_geometry()
    members = pd.read_csv(os.path.join(atlas_dir, "20_tile_members.csv"))
    percentiles = pd.read_csv(os.path.join(recipes_dir, "26_tree_percentiles.csv"))
    values = tile_values(percentiles, members)
    counts = (
        pd.read_csv(os.path.join(recipes_dir, "26_tree_counts.csv"))
        .set_index("dataset")["compounds"]
        .to_dict()
    )
    anchors.update(merged_anchors(percentiles, members, anchors))
    plot = MolportPipelinePlot(geo, counts, anchors, values)
    if not plot.is_available:
        sys.exit("missing geography or step 26 counts")
    plot.fig.set_layout_engine("none")
    _save_keeping_layout(plot, output_dir)
    merge_figure_cells(output_dir, {plot.name: list(plot.cells)})
    print(
        f"saved {plot.name} ({plot.cells[0]} x {plot.cells[1]} cells) -> {output_dir}"
    )
    for step, (dataset, _, _) in STEPS.items():
        v = pd.Series(values[dataset])
        print(
            f"  {step} {dataset:<14} band {band_width(counts[dataset]):.2f} mm, "
            f"{len(v)} dots, value {v.min():.2f}-{v.max():.2f}"
        )


if __name__ == "__main__":
    main()
