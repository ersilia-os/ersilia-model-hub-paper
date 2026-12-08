"""Step 34 - the MolPort selection pipeline as blank atlas maps joined by bands.

A 2 x 6 cell panel (180 x 60 mm, the full page width) for the second half of the atlas figure: the step 26
selection tree (steps F1 to F6, datasets molport_data to molport_acdf) drawn as seven blank 21.6 mm atlas maps
joined by bands. A band's width follows the compounds its step keeps (log scale, ``MM_PER_DECADE`` in
``src/plots_molport_pipeline.py``); its colour is the atlas country of the step's models. No counts are printed.

The model lists per step are a constant in ``src/plots_molport_pipeline.py`` that mirrors step 26.

Inputs
------
output/26_molport_recipes/26_tree_counts.csv  (compounds per dataset)
output/22_atlas_terrain_maps/22_geography.json (map borders)

Outputs
-------
output/34_molport_pipeline/png/34_molport_pipeline.png
output/34_molport_pipeline/pdf/34_molport_pipeline.pdf
output/34_molport_pipeline/figure_cells.json
"""

import json
import os
import sys

import matplotlib.pyplot as plt
import pandas as pd

root = os.path.dirname(os.path.abspath(__file__))
sys.path.append(os.path.join(root, "..", "src"))

from plots_molport_pipeline import STEPS, MolportPipelinePlot, band_width
from plotting_utils import merge_figure_cells

recipes_dir = os.path.join(root, "..", "output", "26_molport_recipes")
terrain_dir = os.path.join(root, "..", "output", "22_atlas_terrain_maps")
output_dir = os.path.join(root, "..", "output", "34_molport_pipeline")
os.makedirs(output_dir, exist_ok=True)


def _save_keeping_layout(plot, folder):
    """Save PNG + PDF without stylia's ``tight_layout``, which would undo the millimetre canvas (as in step 24)."""
    for sub, ext in (("png", ".png"), ("pdf", ".pdf")):
        os.makedirs(os.path.join(folder, sub), exist_ok=True)
        plot.fig.savefig(
            os.path.join(folder, sub, plot.name + ext), dpi=600, transparent=False
        )
    plt.close(plot.fig)


def main():
    with open(os.path.join(terrain_dir, "22_geography.json")) as f:
        geo = json.load(f)
    counts = (
        pd.read_csv(os.path.join(recipes_dir, "26_tree_counts.csv"))
        .set_index("dataset")["compounds"]
        .to_dict()
    )
    plot = MolportPipelinePlot(geo, counts)
    if not plot.is_available:
        sys.exit("missing geography or step 26 counts")
    plot.fig.set_layout_engine("none")
    _save_keeping_layout(plot, output_dir)
    merge_figure_cells(output_dir, {plot.name: list(plot.cells)})
    print(
        f"saved {plot.name} ({plot.cells[0]} x {plot.cells[1]} cells) -> {output_dir}"
    )
    for step, (dataset, _, _) in STEPS.items():
        print(f"  {step} {dataset:<14} band {band_width(counts[dataset]):.2f} mm")


if __name__ == "__main__":
    main()
