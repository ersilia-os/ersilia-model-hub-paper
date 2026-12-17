"""Step 15 — one structure figure per eos19mt antibiotic class motif.

Reads ``config/abx_class_scaffolds.csv`` (24 hand-reviewed class motifs: label, SMILES with numbered
R groups, a SMARTS used only to check example molecules, and a note) and draws each motif as its own
figure. No network access and no other input.

Drawing: the molecule-auditing skill's ``svg_for()`` recipe plus black atoms, every motif at one
shared scale so bonds and labels match across files. See :mod:`plots_abx_structures`.

    python 15_abx_class_scaffolds.py

Outputs
-------
    output/15_abx_class_scaffolds/png/15_<NN>_<class>.png   (600 dpi, cropped to the drawing + 0.5 mm; NN = step 14 row)
    output/15_abx_class_scaffolds/pdf/15_<NN>_<class>.pdf
    output/15_abx_class_scaffolds/15_motif_scales.csv  (measured drawing scale per class)
    output/15_abx_class_scaffolds/figure_cells.json
"""

import os
import sys

import pandas as pd

root = os.path.dirname(os.path.abspath(__file__))
sys.path.append(os.path.join(root, "..", "src"))

from plots_abx_enrichment import bubble_class_order
from plots_abx_structures import (
    save_bubbles_with_motifs,
    save_motif_figures,
    save_motif_row,
)

config_dir = os.path.join(root, "..", "config")
output_dir = os.path.join(root, "..", "output", "15_abx_class_scaffolds")
os.makedirs(output_dir, exist_ok=True)

scaffolds_csv = os.path.join(config_dir, "abx_class_scaffolds.csv")
scales_path = os.path.join(output_dir, "15_motif_scales.csv")

scaffolds = pd.read_csv(scaffolds_csv)
print(f"[15] {len(scaffolds)} class motifs from {os.path.basename(scaffolds_csv)}")

# The motif list is curated by hand, so check it against the classes step 14 actually draws (same
# rule as step 14: a class is drawn unless its odds ratio is NaN or 0 against every pathogen). A new
# snapshot can change that set; this warns instead of failing, since the motifs are still valid drawings.
odds_ratio_csv = os.path.join(
    root, "..", "output", "14_abx_projection", "14_abx_enrichment_odds_ratio.csv"
)
if os.path.exists(odds_ratio_csv):
    odds_ratio = pd.read_csv(odds_ratio_csv, index_col=0)
    # The bubble grid's column order (penams beside penicillins), which the numbers and the row follow.
    odds_ratio = odds_ratio.loc[bubble_class_order(list(odds_ratio.index))]
    drawn = set(odds_ratio.index[~(odds_ratio.fillna(0) == 0).all(axis=1)])
    motifs = set(scaffolds["class"])
    if drawn == motifs:
        print(f"[15] motif list matches the {len(drawn)} classes drawn by step 14")
    else:
        print("[15] WARNING: motif list differs from the classes drawn by step 14")
        print(f"      drawn in step 14, no motif: {sorted(drawn - motifs) or 'none'}")
        print(f"      motif, not drawn in step 14: {sorted(motifs - drawn) or 'none'}")
else:
    print(
        "[15] step 14 output not found: motif list not checked against the drawn classes"
    )

# File names carry step 14's row number (15_01_<class>, 15_02_<class>, ...; 2026-12-07, user-directed)
# so the structures keep the bubble grid's order when placed by hand. A row without a motif keeps its
# number, unused, so every number is the row it belongs to.
numbers = None
if os.path.exists(odds_ratio_csv):
    rows = [c for c in odds_ratio.index if c in drawn]
    numbers = {c: k for k, c in enumerate(rows, start=1)}
    unused = [
        f"{k:02d} ({c})" for c, k in numbers.items() if c not in set(scaffolds["class"])
    ]
    if unused:
        print(f"[15] numbers with no motif file: {', '.join(unused)}")
    missing = [c for c in scaffolds["class"] if c not in numbers]
    if missing:
        sys.exit(f"[15] motifs with no step 14 row, so no number: {missing}")
scale, scales = save_motif_figures(output_dir, scaffolds, prefix="15", numbers=numbers)
scales.to_csv(scales_path, index=False)

# Reported, not acted on: a motif drawn at a different scale would break the "same size" promise.
off = scales[(scales["px_per_unit"] - scale).abs() > 0.01]
print(f"[15] shared scale: {scale:.2f} px per coordinate unit")
print(
    "[15] motifs not drawn at the shared scale: "
    + (", ".join(off["class"]) if len(off) else "none")
)
# --- One row under step 14's bubble grid (2026-12-07, user-directed): the 10 classes with the most
# filled red bubbles in step 14 (odds ratio > 1 and p < 0.05, counted over the 15 pathogens). The top 8
# are clear; four classes tie for the last two places with 4 each (aminoglycosides, ansamycins /
# macrolides, penicillins, polyketides type 1) and the user picked aminoglycosides and penicillins.
# 2026-12-16 (user-directed): aminoglycosides out; quaternary ammonium and pyridinium in, the classes
# behind the C. albicans and S. mansoni bubbles that the manuscript names. 11 motifs. Shown in step 14's
# column order, at most 100 x 15 mm.
ROW_CLASSES = [
    "b_lactams_all",
    "b_lactams_cephalosporins_cephems",
    "fluoroquinolones",
    "quinolines",
    "quinolones",
    "polyketides_type_2",
    "b_lactams_carbapenems",
    "depsipeptides",
    "b_lactams_penicillins",
    "quat_ammonium_cpds",
    "pyridinium",
]
if os.path.exists(odds_ratio_csv):
    row = [c for c in odds_ratio.index if c in ROW_CLASSES]
    plot, angles = save_motif_row(output_dir, scaffolds, row, name="15_motif_row")
    print(
        f"[15] {plot.name}: {plot.page_mm[0]:.1f} x {plot.page_mm[1]:.1f} mm, motifs at "
        f"{plot.scale:.0%} of the single files' size, {plot.gap_mm:.1f} mm between them"
    )
    print("     " + ", ".join(f"{c} {a} deg" for c, a in angles.items()))
else:
    print(
        "[15] step 14 output not found: motif row not drawn (it follows step 14's column order)"
    )

# --- Step 14's bubble figure with this row above it (2026-12-07, user-directed): the row centred over
# the grid, overhanging both ends, each motif joined to its class column by figure 19's leader line.
# Built from step 14's saved odds-ratio and p-value tables, with step 14's "drawn" rule.
p_value_csv = os.path.join(
    root, "..", "output", "14_abx_projection", "14_abx_enrichment_pvalue.csv"
)
if os.path.exists(odds_ratio_csv) and os.path.exists(p_value_csv):
    p_value = pd.read_csv(p_value_csv, index_col=0)
    shown = odds_ratio.index[~(odds_ratio.fillna(0) == 0).all(axis=1)]
    names = pd.read_csv(
        os.path.join(config_dir, "pathogens_of_interest.csv")
    ).set_index("code")
    selection = pd.read_csv(os.path.join(config_dir, "endpoint_selection.csv"))
    class_of = selection.drop_duplicates("organism").set_index("organism")[
        "organism_class"
    ]
    pathogens = pd.DataFrame(
        {"pathogen": names.loc[odds_ratio.columns, "pathogen"].to_numpy()}
    )
    pathogens["organism_class"] = pathogens["pathogen"].map(class_of)
    combo = save_bubbles_with_motifs(
        output_dir,
        odds_ratio.loc[shown],
        p_value.loc[shown, odds_ratio.columns],
        pathogens,
        scaffolds,
        ROW_CLASSES,
        name="15_abx_enrichment_bubbles_motifs",
    )
    print(f"[15] {combo.name}: {combo.page_mm[0]:.1f} x {combo.page_mm[1]:.1f} mm")
else:
    print("[15] step 14 tables not found: bubble figure with motifs not drawn")

print(f"\nDone -> {output_dir}")
