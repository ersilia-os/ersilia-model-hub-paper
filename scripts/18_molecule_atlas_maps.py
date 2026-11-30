"""Step 18 — the molecule x endpoint matrix for the example molecules.

Takes the example molecules in ``config/atlas_molecules.csv`` (ChEMBL approved drugs found in the
reference library; see ``tools/select_atlas_molecules.py``) and, for each, looks up its value in
every atlas endpoint, then turns it into a percentile against the whole 1.35M-compound background.
The reference library is only read; molecules are matched by their library key.

Coverage: original endpoints only. Those in step 07's matrix are read from it; the others are read
from the model's own raw prediction file in ``data/processed/annotation_preds_ref_library`` (only
the needed columns). PCA components and ``eos2b6f`` (no prediction file) have no per-molecule value.
Raw percentile: no direction flip, no threshold.

It also checks how distinguishable the molecule maps are on every candidate layout of step 17
(a diagnostic; the layouts were fixed before any molecule was looked at). The maps themselves are
drawn in step 19.

    python 07_score_matrices.py && python 17_molecule_atlas_map.py
    python 18_molecule_atlas_maps.py [--panels [--limit N]]

Outputs (output/18_molecule_atlas_maps/)
    18_molecules.csv             the molecules (key, name, role, group, ...)
    18_percentiles.csv           molecule key x endpoint: background percentile (0-1)
    18_values.csv                molecule key x endpoint: raw model value
    18_layout_contrast.csv       per layout and smoothing scale: map distinguishability
    png/, pdf/, figure_cells.json   only with --panels: flat per-cell grid panels (superseded)
"""

import argparse
import glob
import os
import sys

import pandas as pd

root = os.path.dirname(os.path.abspath(__file__))
sys.path.append(os.path.join(root, "..", "src"))

from default import ATLAS_CONTRAST_SIGMAS, ATLAS_MOLECULE_LAYOUT, ATLAS_MOLECULES_FILE  # noqa: E402
from eval_atlas_molecules import (  # noqa: E402
    background_percentiles,
    background_percentiles_from_csv,
    map_contrast,
)
from eval_correlations import latest_version_files  # noqa: E402
from plotting_utils import merge_figure_cells  # noqa: E402
from plots_atlas_molecules import MoleculeMapPlot, PercentileKeyPlot  # noqa: E402

config_dir = os.path.join(root, "..", "config")
atlas_dir = os.path.join(root, "..", "output", "17_molecule_atlas_maps")
pred_dir = os.path.join(root, "..", "data", "processed", "annotation_preds_ref_library")
matrix_path = os.path.join(
    root, "..", "output", "07_score_matrices", "07_score_matrix_full.parquet"
)
output_dir = os.path.join(root, "..", "output", "18_molecule_atlas_maps")
os.makedirs(output_dir, exist_ok=True)

parser = argparse.ArgumentParser()
parser.add_argument(
    "--panels",
    action="store_true",
    help="Also draw the flat per-cell grid panels (superseded by the step-19 terrain maps).",
)
parser.add_argument(
    "--limit",
    type=int,
    default=None,
    help="With --panels: draw only the first N molecules.",
)
args = parser.parse_args()


def main():
    mols = pd.read_csv(os.path.join(config_dir, ATLAS_MOLECULES_FILE), comment="#")
    layout = pd.read_csv(
        os.path.join(atlas_dir, f"17_layout_{ATLAS_MOLECULE_LAYOUT}.csv")
    )
    grid = int(layout[["row", "col"]].to_numpy().max()) + 1

    values, pct = background_percentiles(matrix_path, mols["key"], layout["endpoint"])
    # Endpoints not in step 07's matrix: read the model's own raw prediction file (never modified).
    files = latest_version_files(pred_dir)
    todo_ep = [
        e
        for e in layout["endpoint"]
        if pct[e].isna().all() and not e.split(":")[1].startswith("PC")
    ]
    by_model = {}
    for e in todo_ep:
        by_model.setdefault(e.split(":")[0], []).append(e)
    no_file = []
    for i, (model, eps) in enumerate(sorted(by_model.items()), 1):
        if model not in files:
            no_file.append(model)
            continue
        print(f"  [{i}/{len(by_model)}] {model}: {len(eps)} endpoints", flush=True)
        v, p = background_percentiles_from_csv(files[model][1], mols["key"], eps)
        values[eps], pct[eps] = v, p
    if no_file:
        print("no prediction file for:", no_file)
    have = pct.notna().any(axis=0)
    print(
        f"{len(mols)} molecules; {int(have.sum())} of {len(have)} atlas endpoints have values"
    )
    print(f"molecules with no value at all: {int((~pct.notna().any(axis=1)).sum())}")
    mols.to_csv(os.path.join(output_dir, "18_molecules.csv"), index=False)
    pct.round(4).to_csv(os.path.join(output_dir, "18_percentiles.csv"))
    values.to_csv(os.path.join(output_dir, "18_values.csv"))

    # Distinguishability of the molecule maps on every candidate layout (a check, not a tuning
    # target: the layouts were fixed in step 17 before any molecule was looked at).
    relative = pct - pct.mean(axis=0)
    rows = []
    for path in sorted(glob.glob(os.path.join(atlas_dir, "17_layout_*.csv"))):
        name = os.path.basename(path)[len("17_layout_") : -len(".csv")]
        if name == "diagnostics":
            continue
        lay = pd.read_csv(path)
        g = int(lay[["row", "col"]].to_numpy().max()) + 1
        for sg in ATLAS_CONTRAST_SIGMAS:
            rows.append(
                {"layout": name, "sigma": sg, **map_contrast(lay, relative, g, sg)}
            )
    contrast = pd.DataFrame(rows)
    contrast.to_csv(os.path.join(output_dir, "18_layout_contrast.csv"), index=False)
    print(
        contrast.pivot(index="layout", columns="sigma", values="contrast")
        .round(3)
        .to_string()
    )

    if not args.panels:
        return
    todo = mols if args.limit is None else mols.head(args.limit)
    plots = [PercentileKeyPlot()]
    for _, m in todo.iterrows():
        plots.append(
            MoleculeMapPlot(layout, pct.loc[m["key"]], f"18_map_{m['chembl_id']}", grid)
        )
    footprints = {}
    for p in plots:
        p.save(output_dir)
        footprints[p.name] = list(p.cells)
    merge_figure_cells(output_dir, footprints)
    print(f"saved {len(plots)} panels")


if __name__ == "__main__":
    main()
