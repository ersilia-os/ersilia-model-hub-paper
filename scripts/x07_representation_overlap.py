"""How much the Representation models agree on which compounds are near each other.

For every pair of models finished by step x06, and every depth k in ``X07_K_LEVELS``, counts the
neighbours the two models share in each query's top-k list and summarises the fraction
``|top-k(A) ∩ top-k(B)| / k`` over the queries. A query with an empty slot in either list (non-finite
outputs, see x06) is left out of that pair and counted in ``n_queries``.

The pair table is built incrementally: a pair already in ``x07_pair_overlap.csv`` with the same
model versions and stored k is skipped, and only the neighbour files of models in new pairs are
loaded. ``--refresh`` recomputes every pair.

Random expectation: two unrelated top-k lists share k / (N - 1) of their entries on average
(N = 1,355,109): 0.0007% at k = 10 and 0.74% at k = 10,000; written per k in the table.

Figures (exploratory, to be refined) are drawn from the pair table and the ``family`` column of
``config/representation_metrics.csv`` only: per k a clustered model x model heatmap, a family x
family matrix and each model's nearest partner; plus one panel of overlap against k. Models keep
the order of average-linkage clustering at the first k in every panel.

Main figure ``x07_representation_overlap``: 2 x 2 square panels at full print width (180 mm);
a = clustered heatmap at ``FIG_K``; b = per-query shared neighbours (of top ``FIG_K``) between
``FIG_B_REFERENCE`` (morgan-binary-fps) and its ``FIG_B_TOP`` closest models: median dot and
5th-95th percentile line each, coloured by the mean (the panel-a value); c = t-SNE map of the models on
-log10(shared fraction) at ``FIG_K``; d = grey placeholder (in progress).

Usage
-----
    python x07_representation_overlap.py [--refresh]

Outputs
-------
    output/x07_representation_overlap/x07_pair_overlap.csv       one row per model pair (see COLUMNS)
    output/x07_representation_overlap/{png,pdf}/x07_heatmap_k{k}   clustered model x model heatmap
    output/x07_representation_overlap/{png,pdf}/x07_family_k{k}    family x family mean overlap
    output/x07_representation_overlap/{png,pdf}/x07_partner_k{k}   nearest partner per model
    output/x07_representation_overlap/{png,pdf}/x07_overlap_vs_k   overlap against depth, per pair
    output/x07_representation_overlap/{png,pdf}/x07_representation_overlap   main 2 x 2 figure
    output/x07_representation_overlap/x07_partners_{ref}_k{FIG_K}.csv  panel b: per-query shared counts
    output/x07_representation_overlap/x07_tsne_k{FIG_K}.csv    panel c: t-SNE coordinates, output
                                                               dimensions (Airtable), signal, construction
    output/x07_representation_overlap/figure_cells.json
"""

import argparse
import glob
import itertools
import json
import os
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot
import numpy as np
import pandas as pd
import stylia
from scipy.cluster.hierarchy import leaves_list, linkage
from scipy.spatial.distance import squareform
from sklearn.manifold import TSNE

root = os.path.dirname(os.path.abspath(__file__))
sys.path.append(os.path.join(root, "..", "src"))

from airtable_utils import load_airtable_metadata
from default import RANDOM_SEED, REPRESENTATION_METRICS_FILE, X07_K_LEVELS
from plots_representation import (
    FamilyMatrix,
    NearestPartner,
    OverlapCurves,
    OverlapHeatmap,
    model_map,
    pair_matrix,
    partner_boxes,
)
from plotting_colors import hue
from representation_knn import MISSING_INDEX, query_overlaps, unpack_indices

NAME = "x07_representation_overlap"
config_dir = os.path.join(root, "..", "config")
nn_dir = os.path.join(root, "..", "output", "x06_representation_neighbours")
output_dir = os.path.join(root, "..", "output", NAME)
os.makedirs(output_dir, exist_ok=True)
pairs_path = os.path.join(output_dir, "x07_pair_overlap.csv")

# TEMPORARY (2026-12-10, user request): restrict x07 to the models x06 had finished, so the figures can
# be iterated on a fixed set while the full x06 run continues. Set to None to use every finished model.
MODELS_FOR_NOW = None

# Main figure (x07_representation_overlap): 2 x 2 square panels at stylia's full print width (180 mm,
# the "A4 width" of x05). a = clustered heatmap at FIG_K; b-d are grey placeholders for now.
FIG_K = 10000
# Panel b: shared fraction against k for this model paired with every other model (grey lines); the
# highest, median and lowest partner at FIG_K are coloured as in panel a and labelled.
FIG_B_REFERENCE = "eos4wt0"  # morgan-binary-fps
FIG_B_TOP = 25  # panel b: boxes for the reference's top partners at FIG_K
partners_path = os.path.join(output_dir, f"x07_partners_{FIG_B_REFERENCE}_k{FIG_K}.csv")
FIG_GAP = 0.15  # width of the empty middle column, relative to a panel
# Panel c: t-SNE of the models on the distance -log10(shared fraction) at FIG_K. Perplexity 10 kept
# the groups seen in panel a apart; metric MDS gave one mixed cloud (stress 186 with 54 models).
# Chosen by the user after comparing 12 layouts and 8 seeds (2026-12-11).
TSNE_PERPLEXITY = 10
tsne_path = os.path.join(output_dir, f"x07_tsne_k{FIG_K}.csv")

QUERY_BLOCK = 500  # queries unpacked at a time, for all loaded models together
PAIR_KEY = ["model_a", "version_a", "model_b", "version_b", "k_stored"]
STATS = ("mean", "q25", "median", "q75", "zero")  # zero = fraction of queries sharing no neighbour


def load_models() -> pd.DataFrame:
    """Every model x06 has finished: id, version, metric, stored k, library size, file."""
    rows = []
    for path in sorted(glob.glob(os.path.join(nn_dir, "*_qc.json"))):
        with open(path) as f:
            qc = json.load(f)
        rows.append({"model_id": qc["model_id"], "version": qc["version"], "metric": qc["metric"],
                     "k_stored": qc["k"], "n_library": qc["n_library"],
                     "nn_path": path.replace("_qc.json", "_nn.npy")})
    models = pd.DataFrame(rows)
    if MODELS_FOR_NOW is not None:
        models = models[models["model_id"].isin(MODELS_FOR_NOW)].reset_index(drop=True)
    return models


def pending_pairs(models: pd.DataFrame, done: pd.DataFrame) -> list[tuple[int, int]]:
    """Index pairs (a < b, by model id) with no row in the table for their current versions and k."""
    known = set(map(tuple, done[PAIR_KEY].astype(str).to_numpy())) if len(done) else set()
    todo = []
    for a, b in itertools.combinations(range(len(models)), 2):
        ma, mb = models.iloc[a], models.iloc[b]
        key = tuple(str(v) for v in (ma.model_id, ma.version, mb.model_id, mb.version, ma.k_stored))
        if key not in known:
            todo.append((a, b))
    return todo


def compute_pairs(models: pd.DataFrame, todo: list[tuple[int, int]]) -> pd.DataFrame:
    """Overlap statistics for the pending pairs, loading only the models they involve."""
    involved = sorted({i for pair in todo for i in pair})
    sub = models.iloc[involved].reset_index(drop=True)
    pos = {orig: new for new, orig in enumerate(involved)}
    k_stored = int(sub["k_stored"].iloc[0])
    n_library = int(sub["n_library"].iloc[0])
    levels = [k for k in X07_K_LEVELS if k <= k_stored]
    packed = [np.load(p, mmap_mode="r") for p in sub["nn_path"]]
    n_q = packed[0].shape[0]
    fractions = np.full((n_q, len(levels), len(sub), len(sub)), np.nan, dtype=np.float32)
    for s in range(0, n_q, QUERY_BLOCK):
        lists = [unpack_indices(p[s : s + QUERY_BLOCK], k_stored) for p in packed]
        counts = query_overlaps(lists, levels, n_library)
        for li, k in enumerate(levels):
            full = np.stack([(L[:, :k] != MISSING_INDEX).all(axis=1) for L in lists], axis=1)
            both = full[:, :, None] & full[:, None, :]
            fractions[s : s + QUERY_BLOCK, li] = np.where(both, counts[:, li] / k, np.nan)
        print(f"  queries {min(s + QUERY_BLOCK, n_q):,}/{n_q:,}", flush=True)

    rows = []
    for a, b in todo:
        ma, mb = models.iloc[a], models.iloc[b]
        row = {"model_a": ma.model_id, "version_a": ma.version, "metric_a": ma.metric,
               "model_b": mb.model_id, "version_b": mb.version, "metric_b": mb.metric,
               "k_stored": k_stored}
        for li, k in enumerate(levels):
            v = fractions[:, li, pos[a], pos[b]]
            v = v[np.isfinite(v)]
            row[f"n_queries_k{k}"] = len(v)
            row[f"mean_k{k}"] = v.mean()
            row[f"q25_k{k}"], row[f"median_k{k}"], row[f"q75_k{k}"] = np.percentile(v, [25, 50, 75])
            row[f"zero_k{k}"] = float((v == 0).mean())
            row[f"random_k{k}"] = k / (n_library - 1)
        rows.append(row)
    return pd.DataFrame(rows)


def update_pair_table(refresh: bool) -> pd.DataFrame:
    """Add rows for pairs not yet in the table; returns the table for the current models."""
    models = load_models()
    if len(models) < 2:
        sys.exit(f"Need at least two models from x06 in {nn_dir}; found {len(models)}.")
    if models["k_stored"].nunique() != 1 or models["n_library"].nunique() != 1:
        sys.exit("x06 results differ in k or library size; re-run x06 so they match.")
    done = pd.DataFrame() if refresh or not os.path.exists(pairs_path) else pd.read_csv(pairs_path)
    todo = pending_pairs(models, done)
    n_pairs = len(models) * (len(models) - 1) // 2
    print(f"{len(models)} models, {n_pairs} pairs: {n_pairs - len(todo)} in the table, {len(todo)} to compute")
    if todo:
        table = pd.concat([done, compute_pairs(models, todo)], ignore_index=True)
        # A newer version of a model replaces the pairs of its older one.
        table = table.drop_duplicates(subset=["model_a", "model_b"], keep="last")
        table.sort_values(["model_a", "model_b"]).to_csv(pairs_path, index=False)
    table = pd.read_csv(pairs_path)
    current = set(models["model_id"])
    return table[table["model_a"].isin(current) & table["model_b"].isin(current)]


def cluster_linkage(matrix: pd.DataFrame) -> np.ndarray:
    """Average-linkage tree of the models on (1 - overlap)."""
    dist = 1.0 - matrix.to_numpy()
    np.fill_diagonal(dist, 0.0)
    return linkage(squareform(dist, checks=False), "average")


def cluster_order(matrix: pd.DataFrame) -> list[str]:
    """Average-linkage order of models by (1 - overlap)."""
    if len(matrix) < 3:
        return list(matrix.index)
    return list(matrix.index[leaves_list(cluster_linkage(matrix))])


def save_figures(table: pd.DataFrame) -> None:
    """Exploratory panels from the pair table and the config's family column (to be refined).

    Per k: clustered heatmap, family x family matrix and nearest-partner bars; plus one panel of
    overlap against k. Every panel uses the same model order (clustering at the first k).
    """
    config = pd.read_csv(os.path.join(config_dir, REPRESENTATION_METRICS_FILE))
    family = config.set_index("model_id")["family"]
    slugs = load_airtable_metadata(verbose=False).set_index("Identifier")["Slug"]
    ids = sorted(set(table["model_a"]) | set(table["model_b"]))
    names = {i: slugs.get(i, i) for i in ids}
    families = {i: family[i] for i in ids}
    levels = sorted(int(c.split("_k")[1]) for c in table.columns if c.startswith("mean_k"))
    n = len(ids)
    side = min(6, max(2, round(n / 9)))  # heatmap: ~9 models per 3 cm cell, 2 x 2 up to full width
    order = cluster_order(pair_matrix(table, levels[0], ids).fillna(0.0))
    plots = [OverlapCurves(table, pd.Series(families), cells=(3, 3))]
    for k in levels:
        m = pair_matrix(table, k, ids).loc[order, order]
        m.index = m.columns = [names[i] for i in order]
        plots.append(OverlapHeatmap(m, k, cells=(side, side), annotate=n <= 3 * side))
        plots.append(FamilyMatrix(table, pd.Series(families), k, cells=(2, 2)))
        plots.append(NearestPartner(table, families, names, k, cells=(max(2, round(n / 12)), 3)))
    footprints = {}
    for plot in plots:
        if plot.is_available:
            plot.save(output_dir)
            footprints[plot.name] = list(plot.cells)
    with open(os.path.join(output_dir, "figure_cells.json"), "w") as f:
        json.dump(footprints, f, indent=2)


def write_partner_overlaps(table: pd.DataFrame) -> None:
    """Per-query shared-neighbour counts (panel b), written to ``partners_path``.

    For FIG_B_REFERENCE and its FIG_B_TOP partners with the highest mean shared fraction at FIG_K,
    one column per partner and one row per query: how many of the query's top-FIG_K neighbours the
    two models share. A query with an empty slot in either list is NaN (as in the pair table), so
    each column's mean is the pair table's mean_k{FIG_K} x FIG_K. Skipped when the file already
    holds exactly these partners.
    """
    col = f"mean_k{FIG_K}"
    pairs = table[(table["model_a"] == FIG_B_REFERENCE) | (table["model_b"] == FIG_B_REFERENCE)]
    partner = np.where(pairs["model_a"] == FIG_B_REFERENCE, pairs["model_b"], pairs["model_a"])
    top = list(pd.Series(pairs[col].to_numpy(), index=partner).nlargest(FIG_B_TOP).index)
    if os.path.exists(partners_path) and list(pd.read_csv(partners_path, nrows=0).columns[1:]) == top:
        return
    models = load_models().set_index("model_id")
    k_stored = int(models["k_stored"].iloc[0])
    packed = [np.load(models.loc[m, "nn_path"], mmap_mode="r") for m in [FIG_B_REFERENCE] + top]
    n_q = packed[0].shape[0]
    counts = np.full((n_q, len(top)), np.nan)
    for s in range(0, n_q, QUERY_BLOCK):
        lists = [unpack_indices(p[s : s + QUERY_BLOCK], k_stored)[:, :FIG_K] for p in packed]
        shared = query_overlaps(lists, [FIG_K], int(models["n_library"].iloc[0]))[:, 0, 0, 1:]
        full = np.stack([(L != MISSING_INDEX).all(axis=1) for L in lists], axis=1)
        ok = full[:, :1] & full[:, 1:]
        counts[s : s + QUERY_BLOCK] = np.where(ok, shared, np.nan)
    out = pd.DataFrame(counts, columns=top)
    out.insert(0, "query", np.arange(n_q))
    out.to_csv(partners_path, index=False)
    print(f"Per-query overlaps: {FIG_B_REFERENCE} vs its top {len(top)} partners at k = {FIG_K:,}")


def write_tsne(table: pd.DataFrame) -> None:
    """t-SNE coordinates of the models (panel c), written to ``tsne_path``.

    t-SNE on the precomputed distance -log10(mean shared fraction) at FIG_K (0 on the diagonal),
    perplexity ``TSNE_PERPLEXITY``, random start seeded with RANDOM_SEED. Only nearby models are
    meaningful: distances between groups are not preserved. The final KL divergence is printed.
    """
    ids = sorted(set(table["model_a"]) | set(table["model_b"]))
    # -log10 of the shared fraction: matches panel a's log colour scale, so sharing 10x more
    # neighbours is one unit closer. (1 - fraction squeezes every pair into 0.8-0.99 and a layout then
    # spreads the models almost evenly.) Diagonal: fraction 1, distance 0.
    dist = -np.log10(pair_matrix(table, FIG_K, ids).to_numpy())
    np.fill_diagonal(dist, 0.0)
    tsne = TSNE(n_components=2, metric="precomputed", init="random", perplexity=TSNE_PERPLEXITY,
                random_state=RANDOM_SEED)
    xy = tsne.fit_transform(dist)
    meta = load_airtable_metadata(verbose=False).set_index("Identifier")
    config = pd.read_csv(os.path.join(config_dir, REPRESENTATION_METRICS_FILE)).set_index("model_id")
    pd.DataFrame({"model_id": ids, "x": xy[:, 0], "y": xy[:, 1],
                  "dimensions": [int(meta.loc[i, "Output Dimension"]) for i in ids],
                  "signal": [config.loc[i, "signal"] for i in ids],
                  "construction": [config.loc[i, "construction"] for i in ids]}).to_csv(tsne_path, index=False)
    print(f"t-SNE at k = {FIG_K:,}: {len(ids)} models, KL divergence {tsne.kl_divergence_:.4f}")


def panel_letter(ax, letter, x=-0.12, y=1.04):
    """Bold panel letter above the top-left corner of ``ax`` (as in x05)."""
    ax.text(x, y, letter, transform=ax.transAxes, ha="left", va="bottom", fontweight="bold",
            fontsize=stylia.FONTSIZE_BIG)


def save_main_figure(table: pd.DataFrame) -> None:
    """The 2 x 2 main figure: a = clustered heatmap at FIG_K; b = shared fraction against k for
    FIG_B_REFERENCE vs every other model; c = t-SNE map of the models; d = grey placeholder."""
    slugs = load_airtable_metadata(verbose=False).set_index("Identifier")["Slug"]
    ids = sorted(set(table["model_a"]) | set(table["model_b"]))
    names = {i: slugs.get(i, i) for i in ids}
    tree = cluster_linkage(pair_matrix(table, FIG_K, ids).fillna(0.0))
    order = [ids[i] for i in leaves_list(tree)]
    m = pair_matrix(table, FIG_K, ids).loc[order, order]
    m.index = m.columns = [names[i] for i in order]

    # A narrow empty middle column keeps a's colour-bar label clear of b's and d's y labels (the
    # bar is an inset outside a's frame, which tight_layout does not reserve room for).
    fig, axs = stylia.create_figure(2, 3, width=1.0, height=1.0, width_ratios=[1, FIG_GAP, 1])
    ax = axs.next()
    OverlapHeatmap(m, FIG_K, ax=ax, annotate=False)
    panel_letter(ax, "a")
    axs.next().axis("off")
    ax = axs.next()
    partner_boxes(ax, pd.read_csv(partners_path), names, FIG_K)
    stylia.label(ax, xlabel="", ylabel=f"Shared neighbours with {names[FIG_B_REFERENCE]} (of top {FIG_K:,})")
    panel_letter(ax, "b")
    ax = axs.next()
    coords = pd.read_csv(tsne_path)
    model_map(ax, coords, names, label_color=hue("silver", lighten=None))
    stylia.label(ax, xlabel="t-SNE 1", ylabel="t-SNE 2")
    panel_letter(ax, "c")
    for letter in "d":
        axs.next().axis("off")
        ax = axs.next()
        ax.set_facecolor(hue("silver", lighten=0.4))
        ax.set_xticks([])
        ax.set_yticks([])
        ax.set_box_aspect(1)
        stylia.label(ax, xlabel="", ylabel="")
        panel_letter(ax, letter)
    for d in ("png", "pdf"):
        os.makedirs(os.path.join(output_dir, d), exist_ok=True)
        stylia.save_figure(os.path.join(output_dir, d, f"{NAME}.{d}"))
    matplotlib.pyplot.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--refresh", action="store_true", help="Recompute every pair.")
    args = parser.parse_args()
    table = update_pair_table(args.refresh)
    save_figures(table)
    write_partner_overlaps(table)
    write_tsne(table)
    save_main_figure(table)
    print(f"Pair table: {pairs_path} ({len(table)} pairs)")


if __name__ == "__main__":
    main()
