"""Step 05 — EU OpenScreen validation of the ChEMBL pathogen models.

Evaluates how well our step-04 Ersilia model predictions
(``output/04_ersilia_predictions/euopenscreen/{eosid}_{vMajor}.csv``, headline column ``consensus_score``)
rank the actives in the EU OpenScreen screening library — compounds the models never saw in
training. Analyses:

  1. Own primary assay: each of the 7 organisms with an EU OpenScreen primary assay, scored by
     its own model (AUROC + ROC curves + enrichment factor).
  3. Shared vs exclusive hits: AUROC on exclusive actives (hit in 1 of the 7 primary assays, i.e.
     organism-specific) vs shared/non-exclusive actives (hit in >=2, i.e. pan-active), each against
     the same primary inactives.
  4. Cross-organism: model x EU OpenScreen assay AUROC matrix (off-diagonal = a model predicting
     a DIFFERENT organism's data) + per-model specificity index.
  4b. Active-set overlap between the 7 assays' active sets (label-only) — the backdrop for reading
     the cross-organism AUROCs. Two measures, because the sets are very unequal in size: symmetric
     Jaccard |A∩B|/|A∪B|, and directional containment |A∩B|/|A| (the share of row organism A's
     actives also active against B), drawn as a pie matrix sized by each row's active count.
  4c. Hit promiscuity (label-only): how many actives are hits in 1, 2, ... 7 pathogens, plus the
     per-compound table naming the promiscuous (pan-active) ones.
  4d. Summed consensus score across the 7 models, as a boxplot over four hit classes — inactive in
     every assay it was tested in / hit in exactly 1 pathogen / narrow-spectrum (2-3 pathogens) /
     broad-spectrum (>3). Primary assays only, training-set compounds included (raw, no leakage
     filtering). Plus the same data as MAXIMUM score over the 7 models, inactive vs active
     (a hit in >=1 pathogen), on both the raw score scale and after converting each model's score
     to its within-model library percentile (the raw scores are not calibrated across models).
  4e. Own-model rank for exclusive hits: for each hit in exactly 1 pathogen, the rank its own
     pathogen's model gives it among all 7 models (1 = its own pathogen scores it highest).
     Two panels — raw consensus scores, and scores converted to within-model percentiles first
     (the raw scores are not calibrated across models).
  + Per-submodel breakdown (every output column, not just consensus) and a leakage report.

Enterococcus: EU OpenScreen assay EOS300080 tests E. faecalis ATCC 29212, but it is scored with
our only Enterococcus model, the E. faecium ChEMBL model eos81zy. Every step-05 output labels that
row "Enterococcus faecalis*" (EUOS_PATHOGEN_LABEL in src/default.py), and any figure that shows it
needs the caption note in EUOS_LABEL_FOOTNOTE, which is printed at the end of each run.

Every metric (AUROC, AUPRC, BEDROC, EF@1%, EF@5%) is reported both ``raw`` and InChIKey-
``dedup`` (leakage-filtered against the ChEMBL training sets). Missing step-04 model files are
skipped with a logged message. Reads local step-04 outputs and staged labels only; writes nothing outside output/05_euopenscreen_validation.

The ChEMBL-models-on-CoAdd validation is a separate concern and lives in its own step (see
src/eval_coadd.py + src/plots_coadd.py).

Output
------
Everything lands under ``output/05_euopenscreen_validation/``, filed by LEAKAGE STATUS so no number
is ambiguous about whether the models had seen the compound in training. Each of the three dirs
carries its own ``png/``, ``pdf/`` and ``figure_cells.json``.

    <top level>              — no leakage dimension: label-only tables + the leakage audit
        05_leakage_report.csv, 05_active_overlap.csv, 05_hit_promiscuity.csv,
        05_promiscuous_hits.csv
        figures: euos_overlap, active_overlap_jaccard, active_overlap_containment (+ its key),
        hit_promiscuity

    full/                    — training-set compounds KEPT
        05_euopenscreen_auroc.csv, 05_euopenscreen_roc.csv,
        05_hit_exclusivity.csv, 05_cross_organism_euos.csv          (set=raw rows)
        05_consensus_sum_{boxstats,actives}.csv,
        05_consensus_max_{boxstats,actives}.csv,
        05_consensus_max_percentile_{boxstats,actives}.csv,
        05_exclusive_hit_model_rank{,_compounds}.csv
        figures: consensus_sum_by_hit_class, consensus_max_by_activity,
                 consensus_max_percentile_by_activity, exclusive_hit_model_rank_{raw,percentile}

    deduplicated/            — training-set compounds REMOVED
        05_euopenscreen_auroc.csv, 05_euopenscreen_roc.csv,
        05_hit_exclusivity.csv, 05_cross_organism_euos.csv          (set=dedup rows)
        05_specificity_index.csv,
        05_consensus_max_percentile_dedup_{boxstats,actives}.csv,
        05_exclusive_hit_model_rank_dedup{,_compounds}.csv
        figures: euos_roc_grid, euos_shared_enrichment, hit_exclusivity_auroc,
                 cross_organism_heatmap, specificity_index, submodel_auroc_summary,
                 consensus_max_percentile_by_activity_dedup,
                 exclusive_hit_model_rank_percentile_dedup

The long-form metric tables appear in BOTH subfolders, filtered to that folder's ``set``.
The AUROC-family figures sit under ``deduplicated/`` because they plot the leakage-filtered values;
their ``full/`` counterparts exist as data, not as figures.

``individual_performance/`` is a separate analysis family and keeps its own layout (its CSVs
carry a ``set`` column with both variants):

    output/05_euopenscreen_validation/individual_performance/05_submodel_auroc.csv
    output/05_euopenscreen_validation/individual_performance/{code}_submodel_corr.csv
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

# Predictions from step 04: `eosvc download --path output/04_ersilia_predictions` (not fetched by 00).
pred_dir = os.path.join(root, "..", "output", "04_ersilia_predictions")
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
