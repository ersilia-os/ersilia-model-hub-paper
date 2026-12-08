"""Step 21 - panel B of the atlas figure: fifteen compounds on the atlas.

A 4 x 3 cell panel (120 x 90 mm, two thirds of the page width, the height of the step 23 legend): a 5 x 3 grid of
square terrain maps (percentile mode), each captioned with the compound name and its class.

The fifteen compounds are listed in ``COMPOUNDS`` below: the "grid of fifteen" of the parallel selection of molecules with a story
(user, 2026-12-05). Terfenadine, fexofenadine and nilotinib were added to ``config/atlas_molecules.csv`` by hand on 2026-12-07 (all
three are in the reference library, matched by exact flat SMILES as in tools/select_atlas_molecules.py), so the default step 21
run covers all fifteen; ``--molecule-dir`` is no longer needed. The maps themselves are exported by
``22_atlas_terrain_maps.py --names ... --mode percentile --export-arrays``.

Outputs
-------
output/24_atlas_compound_panel/png/24_atlas_compounds.png
output/24_atlas_compound_panel/pdf/24_atlas_compounds.pdf
output/24_atlas_compound_panel/figure_cells.json
"""

import argparse
import json
import os
import sys

import numpy as np
import pandas as pd

root = os.path.dirname(os.path.abspath(__file__))
sys.path.append(os.path.join(root, "..", "src"))

from plots_atlas_compounds import CompoundPanelPlot  # noqa: E402
from plotting_utils import merge_figure_cells  # noqa: E402

COMPOUNDS = (
    "Fluconazole",
    "Linezolid",
    "Pretomanid",
    "Triclabendazole",
    "Chloroquine",
    "Cloxacillin",
    "Piperacillin",
    "Terfenadine",
    "Fexofenadine",
    "Ciprofloxacin",
    "Miltefosine",
    "Nilotinib",
    "Artesunate",
    "Zafirlukast",
    "Emetine",
)
# Caption class where the atlas table has none (non-anti-infectives): labels follow the drugs' usual class.
CLASS_LABEL = {
    "Terfenadine": "Antihistamine",
    "Fexofenadine": "Antihistamine",
    "Nilotinib": "Kinase inhibitor",
    "Zafirlukast": "Leukotriene antagonist",
}

parser = argparse.ArgumentParser()
parser.add_argument(
    "--terrain-dir",
    default=None,
    help="Folder of the step 22 export (default output/22_atlas_terrain_maps).",
)
parser.add_argument(
    "--molecule-dir",
    default=None,
    help="Folder with 21_molecules.csv (default config/atlas_molecules.csv).",
)
parser.add_argument(
    "--out", default=None, help="Write here instead of output/24_atlas_compound_panel."
)
args = parser.parse_args()

terrain_dir = args.terrain_dir or os.path.join(
    root, "..", "output", "22_atlas_terrain_maps"
)
config_dir = os.path.join(root, "..", "config")
output_dir = args.out or os.path.join(root, "..", "output", "24_atlas_compound_panel")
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
    with open(os.path.join(terrain_dir, "22_geography.json")) as f:
        geo = json.load(f)
    geo["provinces"] = [tuple(k) for k in geo["provinces"]]
    arrays = np.load(os.path.join(terrain_dir, "22_terrain_arrays_percentile.npz"))
    if args.molecule_dir:
        mols = pd.read_csv(os.path.join(args.molecule_dir, "21_molecules.csv"))
    else:
        mols = pd.read_csv(os.path.join(config_dir, "atlas_molecules.csv"), comment="#")
    mols = mols.set_index("name")
    items = []
    for name in COMPOUNDS:
        row = mols.loc[name.upper()]
        cid = row["chembl_id"]
        items.append(
            {
                "name": name,
                "line1": CLASS_LABEL.get(name) or str(row["group"]).capitalize(),
                "t": arrays[f"{cid}_t"],
                "rgb": arrays[f"{cid}_rgb"].astype(float) / 255.0,
            }
        )
    with open(os.path.join(terrain_dir, "22_terrain_params.json")) as f:
        params = json.load(f)
    # Percentile maps are on the fixed library scale since 2026-12-08 (no stretch); older runs had a fitted one.
    fit = params["stretch"].get("percentile")
    plot = CompoundPanelPlot(
        geo, items, None if fit is None else (fit["centre"], fit["scale"])
    )
    plot.fig.set_layout_engine("none")
    _save_keeping_layout(plot, output_dir)
    merge_figure_cells(output_dir, {plot.name: list(plot.cells)})
    print(
        f"saved {plot.name} ({plot.cells[0]} x {plot.cells[1]} cells) -> {output_dir}"
    )
    for it in items:
        print(f"  {it['name']:<14} {it['line1']:<28} ")


if __name__ == "__main__":
    main()
