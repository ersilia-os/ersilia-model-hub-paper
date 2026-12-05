"""Step 12b — one structure figure per eos19mt antibiotic class motif.

Reads ``config/abx_class_scaffolds.csv`` (24 hand-reviewed class motifs: label, SMILES with numbered
R groups, a SMARTS used only to check example molecules, and a note) and draws each motif as its own
figure. No network access and no other input.

Drawing: the molecule-auditing skill's ``svg_for()`` recipe plus black atoms, every motif at one
shared scale so bonds and labels match across files. See :mod:`plots_abx_structures`.

    python 12b_abx_class_scaffolds.py

Outputs
-------
    output/12b_abx_class_scaffolds/png/12b_<class>.png   (600 dpi, 30 x 30 mm)
    output/12b_abx_class_scaffolds/pdf/12b_<class>.pdf
    output/12b_abx_class_scaffolds/12b_motif_scales.csv  (measured drawing scale per class)
    output/12b_abx_class_scaffolds/figure_cells.json
"""

import os
import sys

import pandas as pd

root = os.path.dirname(os.path.abspath(__file__))
sys.path.append(os.path.join(root, "..", "src"))

from plots_abx_structures import save_motif_figures

config_dir = os.path.join(root, "..", "config")
output_dir = os.path.join(root, "..", "output", "12b_abx_class_scaffolds")
os.makedirs(output_dir, exist_ok=True)

scaffolds_csv = os.path.join(config_dir, "abx_class_scaffolds.csv")
scales_path = os.path.join(output_dir, "12b_motif_scales.csv")

scaffolds = pd.read_csv(scaffolds_csv)
print(f"[12b] {len(scaffolds)} class motifs from {os.path.basename(scaffolds_csv)}")

scale, scales = save_motif_figures(output_dir, scaffolds, prefix="12b")
scales.to_csv(scales_path, index=False)

# Reported, not acted on: a motif drawn at a different scale would break the "same size" promise.
off = scales[(scales["px_per_unit"] - scale).abs() > 0.01]
print(f"[12b] shared scale: {scale:.2f} px per coordinate unit")
print(
    "[12b] motifs not drawn at the shared scale: "
    + (", ".join(off["class"]) if len(off) else "none")
)
print(f"\nDone -> {output_dir}")
