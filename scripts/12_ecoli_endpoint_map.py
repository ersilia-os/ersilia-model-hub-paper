"""Step 12: map of the E. coli endpoints, placed by how much their top-1000 compounds overlap.

It reads nothing but step 07's score matrix (plus two small config files), so it needs neither
step 08's antibiotic matrix nor step 09's Jaccard cache.

For every E. coli endpoint selected in ``config/endpoint_selection.csv`` it takes the 1,000
highest-scoring compounds of the 1,355,109-compound reference library and counts, for every pair of
endpoints, how many of those compounds they share. Those counts become distances
(``1 - s / (2N - s)``), laid out in two dimensions by classical MDS (PCoA). Each dot is coloured by
the share of its top 1,000 that the ``eos2xeq`` ``is_sim_known_ab`` flag marks as similar to a known
antibiotic, and sized by the endpoint's training set (``config/ecoli_endpoints_summary.csv``).
The Figure 3 panel is the PCoA layout turned by 45 degrees; the legends are 6 pt, and the plot fits
its view so every dot clears them (it logs "view refitted ..." when the requested view does not).

Models used: eos5eya, eos3dys, eos5nqn, eos6m2k, eos1soi, eos3f8h, eos4e40, eos8bpb (the E. coli
endpoints) and eos2xeq (the ``is_sim_known_ab`` flag). Random seed: none needed, PCoA is
deterministic (``RANDOM_SEED`` is printed for the record).

Requires step 07 (``python 07_score_matrices.py``).

Outputs
-------
    output/12_ecoli_endpoint_map/12_ecoli_overlap_top1000_matrix.csv   (endpoint x endpoint)
    output/12_ecoli_endpoint_map/12_ecoli_endpoint_summary.csv         (one row per endpoint)
    output/12_ecoli_endpoint_map/{png,pdf}/12_ecoli_endpoint_map.*         (Figure 3 panel: PCoA layout, 45 x 45 mm)
    output/12_ecoli_endpoint_map/{png,pdf}/12_ecoli_endpoint_map_metric.*  (metric MDS from the PCoA start)
    output/12_ecoli_endpoint_map/figure_cells.json
    output/12_ecoli_endpoint_map/seeds/        (only with --n-seeds: one map per seed + layouts CSV)
"""

import argparse
import json
import os
import sys

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

root = os.path.dirname(os.path.abspath(__file__))
sys.path.append(os.path.join(root, "..", "src"))

from default import (  # noqa: E402
    ACTIVITY_BINARIZE_TOP_N, ECOLI_MAP_EDGE_MIN,
    ECOLI_MAP_EDGE_STRONG_MIN, RANDOM_SEED,
)
from eval_correlations import topn_overlap_matrix  # noqa: E402
from eval_endpoint_map import (  # noqa: E402
    align_layout, classical_mds, fraction_flagged, jaccard_distance, shared_counts, smacof_layout,
    topn_masks,
)
from plots_ecoli_map import EcoliEndpointMapPlot  # noqa: E402

parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
parser.add_argument(
    "--n-seeds", type=int, default=0,
    help="Also draw this many metric-MDS (SMACOF) layouts from random starts, seeds RANDOM_SEED, "
         "RANDOM_SEED + 1, ..., into output/12_ecoli_endpoint_map/seeds/ (default: none).")
args = parser.parse_args()

TOP_N = ACTIVITY_BINARIZE_TOP_N
PATHOGEN_CODE = "ecoli"
FLAG_COLUMN = "eos2xeq:is_sim_known_ab"

config_dir = os.path.join(root, "..", "config")
parquet_path = os.path.join(root, "..", "output", "07_score_matrices", "07_score_matrix_full.parquet")
output_dir = os.path.join(root, "..", "output", "12_ecoli_endpoint_map")
os.makedirs(output_dir, exist_ok=True)

if not os.path.exists(parquet_path):
    sys.exit(f"Missing {parquet_path}. Run `python 07_score_matrices.py` first.")

# --- Which endpoints: the selected E. coli rows of the endpoint selection, in file order. -------
pathogens = pd.read_csv(os.path.join(config_dir, "pathogens_of_interest.csv"))
pathogen_name = pathogens.set_index("code").loc[PATHOGEN_CODE, "pathogen"]
selection = pd.read_csv(os.path.join(config_dir, "endpoint_selection.csv"))
endpoints = selection[(selection["selected"] == "Yes") & (selection["organism"] == pathogen_name)]
labels = [f"{m}:{c}" for m, c in zip(endpoints["model_id"], endpoints["column_name"])]
models = endpoints["model_id"].tolist()
print(f"[ecoli-map] {len(labels)} selected {pathogen_name} endpoints across {len(set(models))} models")

# --- Scores: only these columns and the antibiotic-resemblance flag. -----------------------------
scores = pd.read_parquet(parquet_path, columns=labels + [FLAG_COLUMN])
flag = scores.pop(FLAG_COLUMN).to_numpy()
print(f"[ecoli-map] read {scores.shape[0]:,} compounds x {scores.shape[1]} endpoints from the "
      f"step 07 matrix")

# --- Top sets, shared counts, resemblance share. -------------------------------------------------
masks, ties = topn_masks(scores, TOP_N)
shared = shared_counts(masks, labels)
reference = topn_overlap_matrix(scores, TOP_N)
assert np.array_equal(shared.to_numpy(), reference.to_numpy()), (
    "the shared counts differ from eval_correlations.topn_overlap_matrix")
assert (np.diag(shared.to_numpy()) == TOP_N).all(), "a top set does not have exactly TOP_N members"
fraction, unflagged = fraction_flagged(masks, flag)
if unflagged:
    print(f"[ecoli-map] {unflagged} compound(s) in the top sets have no {FLAG_COLUMN} value "
          "(counted as not similar)")
if ties:
    print("[ecoli-map] top set not uniquely defined (compounds tied with the last member were "
          "left out):")
    for name, left_out in ties.items():
        print(f"    {name:<45} {left_out} tied compound(s) left out")

# --- Annotations: training-set size per endpoint. -----------------------------------------------
annotations = pd.read_csv(os.path.join(config_dir, "ecoli_endpoints_summary.csv"), dtype=str)
annotations["label"] = annotations["model_id"] + ":" + annotations["column_name"]
annotations = annotations.set_index("label")
missing = [lab for lab in labels if lab not in annotations.index]
assert not missing, f"endpoints without a row in config/ecoli_endpoints_summary.csv: {missing}"
training = pd.to_numeric(annotations.loc[labels, "training_compounds"], errors="coerce").to_numpy()

# --- Layout. -------------------------------------------------------------------------------------
distance = jaccard_distance(shared.to_numpy(), TOP_N)
xy = classical_mds(distance)
upper = np.triu_indices(len(labels), 1)
embedded = np.linalg.norm(xy[:, None] - xy[None], axis=-1)[upper]
rho = spearmanr(shared.to_numpy()[upper], embedded).statistic
print(f"[ecoli-map] PCoA (no random start; RANDOM_SEED {RANDOM_SEED} not used): Spearman rho "
      f"between shared count and map distance = {rho:.2f} (-1 would be a perfect layout)")

# Metric MDS (SMACOF) started from the PCoA solution: it refines the PCoA layout to lower the stress,
# and is deterministic (no random start). Turned onto the PCoA layout so the two read alike.
metric_xy, metric_stress = smacof_layout(distance, RANDOM_SEED, init="classical_mds")
metric_xy = align_layout(metric_xy, xy)
metric_embedded = np.linalg.norm(metric_xy[:, None] - metric_xy[None], axis=-1)[upper]
metric_rho = spearmanr(shared.to_numpy()[upper], metric_embedded).statistic
print(f"[ecoli-map] metric MDS from the PCoA start: normalised stress {metric_stress:.4f}, "
      f"Spearman rho {metric_rho:.2f}")

# --- Tables. -------------------------------------------------------------------------------------
shared.to_csv(os.path.join(output_dir, f"12_ecoli_overlap_top{TOP_N}_matrix.csv"))
off_diagonal = shared.to_numpy() - np.diag(np.diag(shared.to_numpy()))
summary = pd.DataFrame({
    "endpoint": labels,
    "model_id": models,
    "shared_with_others": off_diagonal.sum(axis=1).astype(int),
    "fraction_similar_to_known_antibiotic": fraction,
    "training_compounds": training,
    "pcoa_1": xy[:, 0],
    "pcoa_2": xy[:, 1],
    "metric_mds_1": metric_xy[:, 0],
    "metric_mds_2": metric_xy[:, 1],
})
summary.to_csv(os.path.join(output_dir, "12_ecoli_endpoint_summary.csv"), index=False)

# --- Figure. -------------------------------------------------------------------------------------
# Models named on the map instead of in a legend: eight labels evenly spaced on a circle of radius
# 0.40 (fraction of the axes) round (0.5, 0.55). The bottom label sits in the gap between the size key and
# the colour bar. Models are assigned to places, and labels to dots, so the total line length is minimal.
CALLOUT_RING = (list(dict.fromkeys(models)), (0.5, 0.59), 0.40)

# Hand adjustment (user-directed): the eos5nqn label sits in the blank space upper left of its largest endpoint and points to it.
CALLOUT_ADJUST = {
    "eos5nqn": {"place": (0.15, 0.755), "target": "largest"},
    "eos5eya": {"place": (0.20, 0.30), "target": "nearest"},
}

# Figure 3 panel: the PCoA layout (user-directed, 2026-12-02; it was metric MDS earlier the same day).
# The metric-MDS map is kept beside it. Rotation 45 (user-directed, 2026-12-06; was 350): with the v1
# eos5eya consensus and the 6 pt legends, 350 needed a ~2x zoom-out to keep the dots off the model
# legend, 45 only ~13%. The plot fits view_pad / view_shift itself when the asked view does not clear
# the legends, and logs what it used.
plot = EcoliEndpointMapPlot(xy, labels, fraction, training,
                            view_pad=0.672, view_shift=(0.07, -0.10), rotation=45.0,
                            shared=shared,
                            edge_min=ECOLI_MAP_EDGE_MIN)
plot.save(output_dir)
print(f"[ecoli-map] {plot.n_edges} grey lines between endpoints sharing more than {ECOLI_MAP_EDGE_MIN} compounds; {plot.n_forced} of them pass under another dot (no arc clears the other dots); by tier: {plot.n_tiers[0]} light grey, {plot.n_tiers[1]} above {ECOLI_MAP_EDGE_STRONG_MIN} (dark grey)")
metric_plot = EcoliEndpointMapPlot(metric_xy, labels, fraction, training,
                                 name="12_ecoli_endpoint_map_metric",
                                 view_pad=0.92, view_shift=(0.30, 0.10),
                                 shared=shared,
                                 edge_min=ECOLI_MAP_EDGE_MIN)
metric_plot.save(output_dir)
with open(os.path.join(output_dir, "figure_cells.json"), "w") as f:
    json.dump({p.name: list(p.cells) for p in (plot, metric_plot)}, f, indent=2)

# --- Optional: layouts from several random starts. PCoA has no random start, so seeds only matter
# for metric MDS (SMACOF), which finds a local minimum of the stress from a random initial layout.
# Each is rotated or reflected onto the PCoA layout so the maps can be compared by eye; that changes
# no distance.
if args.n_seeds:
    seeds_dir = os.path.join(output_dir, "seeds")
    os.makedirs(seeds_dir, exist_ok=True)
    rows = []
    print(f"\n[ecoli-map] {args.n_seeds} metric-MDS layouts (SMACOF, random start):")
    for seed in range(RANDOM_SEED, RANDOM_SEED + args.n_seeds):
        layout, stress = smacof_layout(distance, seed)
        layout = align_layout(layout, xy)
        dist = np.linalg.norm(layout[:, None] - layout[None], axis=-1)[upper]
        seed_rho = spearmanr(shared.to_numpy()[upper], dist).statistic
        print(f"    seed {seed}: normalised stress {stress:.4f}, Spearman rho {seed_rho:.2f}")
        seed_plot = EcoliEndpointMapPlot(layout, labels, fraction, training,
                                         name=f"12_ecoli_endpoint_map_seed{seed}")
        seed_plot.save(seeds_dir)
        rows.append(pd.DataFrame({"seed": seed, "endpoint": labels, "x": layout[:, 0],
                                  "y": layout[:, 1], "stress": stress, "spearman_rho": seed_rho}))
    pd.concat(rows).to_csv(os.path.join(seeds_dir, "12_ecoli_seed_layouts.csv"), index=False)

# --- Console summary: reported, not interpreted. -------------------------------------------------
pairs = pd.Series(shared.to_numpy()[upper],
                  index=[(labels[i], labels[j]) for i, j in zip(*upper)])
print(f"\n[ecoli-map] {len(pairs)} pairs: median {pairs.median():.0f} of {TOP_N} shared, "
      f"range {pairs.min():.0f}-{pairs.max():.0f}")
print("\n  strongest 5 pairs:")
for (a, b), v in pairs.sort_values(ascending=False).head(5).items():
    print(f"    {a:<45} {b:<45} {v:.0f}")
print("\n  weakest 5 pairs:")
for (a, b), v in pairs.sort_values().head(5).items():
    print(f"    {a:<45} {b:<45} {v:.0f}")
print("\n  share of the top set similar to a known antibiotic, by endpoint:")
for lab, v in sorted(zip(labels, fraction), key=lambda t: -t[1]):
    print(f"    {lab:<45} {v:.3f}")
print(f"\nDone -> {output_dir}")
