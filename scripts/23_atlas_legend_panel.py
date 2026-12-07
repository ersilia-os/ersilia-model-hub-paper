"""Step 20 - the legend panel of the atlas figure.

A 2 x 3 cell portrait panel (60 x 90 mm, one third of the two-column page width): a numbered miniature of the atlas with
its tile outlines, and the numbered key of countries and provinces. Antibiotic classes is
a country of its own (``config/atlas_categories.csv``).

Outputs
-------
output/23_atlas_legend_panel/png/23_atlas_legend.png
output/23_atlas_legend_panel/pdf/23_atlas_legend.pdf
output/23_atlas_legend_panel/figure_cells.json
"""

import json
import os
import sys

import numpy as np
import pandas as pd

root = os.path.dirname(os.path.abspath(__file__))
sys.path.append(os.path.join(root, "..", "src"))

from plots_atlas import category_colors  # noqa: E402
from plots_atlas_legend import AtlasLegendPlot  # noqa: E402
from plotting_utils import merge_figure_cells  # noqa: E402

atlas_dir = os.path.join(root, "..", "output", "20_endpoint_atlas_layout")
geo_path = os.path.join(
    root, "..", "output", "22_atlas_terrain_maps", "22_geography.json"
)
output_dir = os.path.join(root, "..", "output", "23_atlas_legend_panel")
os.makedirs(output_dir, exist_ok=True)


def _save_keeping_layout(plot, folder):
    """Save PNG + PDF without stylia's ``tight_layout``, which would undo the millimetre canvas."""
    import matplotlib.pyplot as plt

    for sub, ext in (("png", ".png"), ("pdf", ".pdf")):
        os.makedirs(os.path.join(folder, sub), exist_ok=True)
        plot.fig.savefig(
            os.path.join(folder, sub, plot.name + ext), dpi=600, transparent=False
        )
    plt.close(plot.fig)


def main():
    layout = pd.read_csv(os.path.join(atlas_dir, "20_atlas_layout.csv"))
    with open(geo_path) as f:
        geo = json.load(f)
    geo["provinces"] = [tuple(k) for k in geo["provinces"]]
    # The raster is stored as one base-36 character per pixel (10 px per cell), row by row.
    geo["label_province"] = np.array(
        [int(ch, 36) for ch in geo["label_raster"]]
    ).reshape(geo["label_raster_shape"])
    plot = AtlasLegendPlot(geo, category_colors(layout))
    plot.fig.set_layout_engine("none")
    _save_keeping_layout(plot, output_dir)
    merge_figure_cells(output_dir, {plot.name: list(plot.cells)})
    print(
        f"saved {plot.name} ({plot.cells[0]} x {plot.cells[1]} cells) -> {output_dir}"
    )


if __name__ == "__main__":
    main()
