"""Step 13 — reference-library chemical-space projection, coloured by pathogen activity.

``eos1klk`` (2D projector, Task=Representation/Projection) computes four 2D layouts — PCA, UMAP,
t-SNE, TMAP — of the same ~1.35M-compound reference library staged by ``00_download_data.py``.
This script draws one figure per layout, all in the same format (2026-12-06, user-directed): a 2 x 8
grid, one panel per organism, each organism's top ``PROJECTION_TOP_N`` compounds (a rank cutoff,
never a score threshold) drawn as a density-shaded scatter over the silver full-library density, and
a vertical density key in the 16th cell.

The organisms, their order and their top-N compounds come from step 10's AUROC matrix
(``output/10_auroc_matrix/10_organism_scores.parquet`` and ``10_row_order_comparison.csv``), so
every figure shows the same 15-organism order and the same highlighted compounds as the matrix.
**Step 10 must run first.** See ``src/plots_projection.AurocMatchedProjectionGridPlot`` for the
figure and ``src/eval_projection.auroc_matched_top_n_per_organism`` for the selection.

The per-pathogen top-N by ``consensus_score`` (``13_top{PROJECTION_TOP_N}_per_pathogen.csv``) is
still written, because step 14 reads it. The eos3dys (CoAdd) figure was removed 2026-12-06.

See ``src/eval_projection.py`` for the memory approach: prediction columns are read
``usecols``-restricted and in chunks, reduced immediately to top-N rows, and the SMILES ``input``
column is never read.

    python 10_auroc_matrix.py
    python 13_reference_library_projection.py

Outputs
-------
    output/13_reference_library_projection/13_{method}_background.csv
    output/13_reference_library_projection/13_top{PROJECTION_TOP_N}_per_pathogen.csv
    output/13_reference_library_projection/png/13_{method}_top{PROJECTION_TOP_N}_pathogens.png
    output/13_reference_library_projection/pdf/13_{method}_top{PROJECTION_TOP_N}_pathogens.pdf
    output/13_reference_library_projection/figure_cells.json
"""

import os
import sys

root = os.path.dirname(os.path.abspath(__file__))
sys.path.append(os.path.join(root, "..", "src"))

from airtable_utils import prediction_version  # noqa: E402
from default import ISAURA_PREDS_SUBDIR, PROJECTION_MODEL_ID  # noqa: E402
from eval_projection import run_all, run_auroc_matched  # noqa: E402
from plots_projection import save_projection_figures  # noqa: E402

config_dir = os.path.join(root, "..", "config")
projection_file = os.path.join(
    root, "..", "data", "processed", ISAURA_PREDS_SUBDIR,
    f"{PROJECTION_MODEL_ID}_{prediction_version(PROJECTION_MODEL_ID)}.csv",
)
pred_dir = os.path.join(root, "..", "data", "processed", ISAURA_PREDS_SUBDIR)
pathogens_csv = os.path.join(config_dir, "pathogens_of_interest.csv")
output_dir = os.path.join(root, "..", "output", "13_reference_library_projection")
os.makedirs(output_dir, exist_ok=True)

# The figures read step 10's OWN output (top-N per organism and row order) rather than recomputing
# the merge here.
auroc_matrix_output_dir = os.path.join(root, "..", "output", "10_auroc_matrix")
auroc_matched_scores_parquet = os.path.join(auroc_matrix_output_dir, "10_organism_scores.parquet")
auroc_matched_row_order_csv = os.path.join(auroc_matrix_output_dir, "10_row_order_comparison.csv")

if not os.path.exists(projection_file):
    sys.exit(
        f"Missing {projection_file}. Run `python 00_download_data.py` first "
        f"(it fetches {PROJECTION_MODEL_ID} explicitly in Section 4)."
    )
missing = [p for p in (auroc_matched_scores_parquet, auroc_matched_row_order_csv)
           if not os.path.exists(p)]
if missing:
    sys.exit(f"Missing step 10 output ({', '.join(missing)}). Run `python 10_auroc_matrix.py` first.")

# run_all returns the loaded ~1.35M-row projection table so the matched table reuses it rather than
# reading the same file a second time.
proj = run_all(projection_file=projection_file, pred_dir=pred_dir, pathogens_csv=pathogens_csv,
               output_dir=output_dir)
table = run_auroc_matched(proj, auroc_matched_scores_parquet, auroc_matched_row_order_csv)
save_projection_figures(output_dir, table)
print(f"\nDone -> {output_dir}")
