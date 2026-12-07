"""Step 05 — EU OpenScreen validation of the ChEMBL pathogen models.

Evaluates how well the ChEMBL model predictions
(``data/raw/chembl_predictions/euopenscreen/{eosid}_{vMajor}.csv``, headline column ``consensus_score``)
rank the actives in the EU OpenScreen screening library — compounds the models never saw in
training. Analyses:

  1. Own primary assay: each of the 7 organisms with an EU OpenScreen primary assay, scored by
     its own model (AUROC + ROC curves + enrichment factor).
  3. Shared vs exclusive hits: AUROC on exclusive actives (hit in 1 of the 7 primary assays, i.e.
     organism-specific) vs shared/non-exclusive actives (hit in >=2, i.e. pan-active), each against
     the same primary inactives.
  4. Cross-organism: model x EU OpenScreen assay AUROC matrix (off-diagonal = a model predicting
     a DIFFERENT organism's data) + per-model specificity index.
  4b. Active-set overlap between the 7 assays' active sets (label-only, table only) — the backdrop
     for reading the cross-organism AUROCs: symmetric Jaccard |A∩B|/|A∪B| and directional
     containment |A∩B|/|A| (the share of row organism A's actives also active against B).
  4c. Hit promiscuity (label-only): how many actives are hits in 1, 2, ... 7 pathogens, plus the
     per-compound table naming the promiscuous (pan-active) ones.
  4d. Summed consensus score across the 7 models, as a boxplot over four hit classes — inactive in
     every assay it was tested in / hit in exactly 1 pathogen / narrow-spectrum (2-3 pathogens) /
     broad-spectrum (>3). Primary assays only. Plus the same data as MAXIMUM score over the 7
     models, inactive vs active (a hit in >=1 pathogen), after converting each model's score to its
     within-model library percentile (the raw scores are not calibrated across models).
  4e. Own-model rank for exclusive hits: for each hit in exactly 1 pathogen, the rank its own
     pathogen's model gives it among all 7 models (1 = its own pathogen scores it highest), on
     within-model percentile scores.
  + Per-submodel breakdown (every output column, not just consensus) and a leakage report.

Enterococcus: EU OpenScreen assay EOS300080 tests E. faecalis ATCC 29212, but it is scored with
our only Enterococcus model, the E. faecium ChEMBL model eos81zy. Every step-05 output labels that
row "Enterococcus faecalis*" (EUOS_PATHOGEN_LABEL in src/default.py), and any figure that shows it
needs the caption note in EUOS_LABEL_FOOTNOTE, which is printed at the end of each run.

Every model-based result is InChIKey-deduplicated: compounds in the ChEMBL training sets are
removed (per model for single-model metrics, across all 7 models for the multi-model analyses
4d-4e). The leakage report records how many were removed. Missing prediction files are
skipped with a logged message. Reads the staged predictions and labels only; writes nothing outside output/05_euopenscreen_validation.

The ChEMBL-models-on-CoAdd validation is a separate concern and lives in its own step (see
src/eval_coadd.py + src/plots_coadd.py).

Output
------
Everything lands under ``output/05_euopenscreen_validation/``. Each dir carries its own ``png/``,
``pdf/`` and ``figure_cells.json``.

    <top level>              — no leakage dimension: label-only tables + the leakage audit
        05_leakage_report.csv, 05_active_overlap.csv, 05_hit_promiscuity.csv,
        05_promiscuous_hits.csv
        figures: euos_overlap (+ its key), hit_promiscuity

    deduplicated/            — training-set compounds REMOVED
        05_euopenscreen_auroc.csv, 05_euopenscreen_roc.csv,
        05_hit_exclusivity.csv, 05_hit_exclusivity_percentiles.csv,
        05_cross_organism_euos.csv                                   (set=dedup rows)
        05_specificity_index.csv,
        05_consensus_sum_dedup_{boxstats,actives}.csv,
        05_consensus_max_percentile_dedup_{boxstats,actives,roc}.csv,
        05_exclusive_hit_model_rank_dedup{,_compounds}.csv
        figures: euos_roc_grid, hit_exclusivity_auroc (+ key),
                 hit_exclusivity_events, cross_organism_heatmap, specificity_index,
                 submodel_auroc_summary (+ key), consensus_sum_by_hit_class_dedup,
                 consensus_max_percentile_roc_dedup, consensus_max_percentile_by_activity_dedup,
                 exclusive_hit_model_rank_percentile_dedup (+ key)

``individual_performance/`` is a separate analysis family and keeps its own layout (its CSVs
carry a ``set`` column with both variants):

    output/05_euopenscreen_validation/individual_performance/05_submodel_auroc.csv
    output/05_euopenscreen_validation/individual_performance/{png,pdf}/<panel>.{png,pdf}
"""

import os
import sys

root = os.path.dirname(os.path.abspath(__file__))
sys.path.append(os.path.join(root, "..", "src"))

from default import EUOS_LABEL_FOOTNOTE
from eval_euopenscreen import run_all
from plots_euopenscreen import (
    save_euopenscreen_figures,
    save_individual_performance_figures,
)

# ChEMBL model predictions, in this repo's eosvc only: `eosvc download --path data/raw/chembl_predictions`.
pred_dir = os.path.join(root, "..", "data", "raw", "chembl_predictions")
# Ground-truth labels staged by 00_download_data.py.
euos_root = os.path.join(root, "..", "data", "raw", "euopenscreen_data")
# ChEMBL training sets of the pathogen models (for the leakage/dedup filter), staged by 00.
datasets_dir = os.path.join(root, "..", "data", "raw", "chembl_model_datasets")
config_path = os.path.join(root, "..", "config", "pathogens_of_interest.csv")
output_dir = os.path.join(root, "..", "output", "05_euopenscreen_validation")
os.makedirs(output_dir, exist_ok=True)

run_all(
    pred_dir=pred_dir,
    euos_root=euos_root,
    datasets_dir=datasets_dir,
    config_path=config_path,
    output_dir=output_dir,
)
save_euopenscreen_figures(output_dir)
save_individual_performance_figures(os.path.join(output_dir, "individual_performance"))

print(f"\nDone → {output_dir}")

print(f"\nCaption note for Enterococcus rows: {EUOS_LABEL_FOOTNOTE}")
