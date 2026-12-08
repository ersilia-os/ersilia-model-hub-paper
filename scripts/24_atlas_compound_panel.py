"""Step 24 - panel B of the atlas figure: fifteen compounds on the atlas.

A 4 x 3 cell panel (120 x 90 mm, two thirds of the page width, the height of the step 23 legend): a 5 x 3 grid of
square terrain maps (percentile mode), each captioned with the compound name and its class.

Anti-infectives only (user decision 2026-12-08): eleven approved drugs from the reference library (``COMPOUNDS``) and four
new-class compounds from the 2024-2026 literature (``NEW_COMPOUNDS``), chosen by the user on 2026-12-08 for the most structured
maps among eight candidates. The approved drugs' maps come from step 22 (``--export-arrays``); the new compounds are not in the
reference library, so their maps come from a step 32 run (``literature_panel``), which runs the atlas models live and places each
value in the reference-library distribution. Both use the same step 20 geography and the fixed 0-100 library scale.
Terfenadine, fexofenadine, nilotinib and zafirlukast were dropped from the panel on 2026-12-08 (not anti-infectives).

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
    "Ciprofloxacin",
    "Miltefosine",
    "Artesunate",
    "Emetine",
)
# New-class compounds from config/literature_compounds.csv, drawn by step 32 (run, compound_id, caption).
# They fill the last four positions of the grid. DN1 and NG1 were designed with models trained on the
# screens behind eos18ie and eos69jj, which feed the antibacterial tiles (see config/literature_compounds.csv).
NEW_COMPOUNDS_RUN = "literature_panel"
NEW_COMPOUNDS = (
    ("Butyrolactol A", "LIT023", "New antifungal"),
    ("DN1", "LIT036", "New antibacterial"),
    ("NG1", "LIT014", "New antibacterial"),
    ("LEI-800", "LIT017", "New antibacterial"),
)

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
new_terrain_dir = os.path.join(
    root, "..", "output", "32_terrain_new_compounds", NEW_COMPOUNDS_RUN, "maps"
)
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
                "line1": str(row["group"]).capitalize(),
                "t": arrays[f"{cid}_t"],
                "rgb": arrays[f"{cid}_rgb"].astype(float) / 255.0,
            }
        )
    with open(os.path.join(new_terrain_dir, "22_geography.json")) as f:
        if json.load(f) != json.load(open(os.path.join(terrain_dir, "22_geography.json"))):
            sys.exit(f"{new_terrain_dir} was drawn on another geography: rerun step 32 --stage map")
    new_arrays = np.load(os.path.join(new_terrain_dir, "22_terrain_arrays_percentile.npz"))
    for name, cid, caption in NEW_COMPOUNDS:
        items.append(
            {
                "name": name,
                "line1": caption,
                "t": new_arrays[f"{cid}_t"],
                "rgb": new_arrays[f"{cid}_rgb"].astype(float) / 255.0,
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
