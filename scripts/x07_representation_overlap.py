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

Main figure ``x07_representation_overlap``: two rows at full print width (180 mm), a square
and a wide panel each; a = clustered heatmap at ``FIG_K`` (optimal leaf order, outliers first);
b = each model's spread of a's values across the other models (median dot, 5th-95th percentile
line coloured by x); c = per-query shared neighbours (of top ``FIG_K``) between
``FIG_B_REFERENCE`` (morgan-binary-fps) and every other model: median dot and 5th-95th
percentile line each, coloured as b; d = t-SNE map of the models on -log10(shared fraction) at
``FIG_K``, with shaded regions and ID call-outs. Only Featurization models are used
(``SUBTASKS``).

Usage
-----
    python x07_representation_overlap.py [--refresh] [--exploratory]

Outputs
-------
    output/x07_representation_overlap/x07_pair_overlap.csv       one row per model pair (see COLUMNS)
    output/x07_representation_overlap/{png,pdf}/x07_heatmap_k{k}   clustered model x model heatmap
    output/x07_representation_overlap/{png,pdf}/x07_family_k{k}    family x family mean overlap
    output/x07_representation_overlap/{png,pdf}/x07_partner_k{k}   nearest partner per model
    output/x07_representation_overlap/{png,pdf}/x07_overlap_vs_k   overlap against depth, per pair
    output/x07_representation_overlap/{png,pdf}/x07_representation_overlap   main 2 x 2 figure
    output/x07_representation_overlap/x07_partners_{ref}_k{FIG_K}.csv  panel c: per-query shared counts
    output/x07_representation_overlap/x07_tsne_k{FIG_K}.csv    panel d: t-SNE coordinates, output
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
from scipy.cluster.hierarchy import leaves_list, linkage, optimal_leaf_ordering, to_tree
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
    row_distributions,
)
from plotting_colors import (
    REPRESENTATION_SIGNAL_COLORS,
    hue,
    representation_signal_group,
)
from representation_knn import MISSING_INDEX, query_overlaps, unpack_indices

NAME = "x07_representation_overlap"
config_dir = os.path.join(root, "..", "config")
nn_dir = os.path.join(root, "..", "output", "x06_representation_neighbours")
output_dir = os.path.join(root, "..", "output", NAME)
os.makedirs(output_dir, exist_ok=True)
pairs_path = os.path.join(output_dir, "x07_pair_overlap.csv")

# Only Representation > Featurization models enter the pair table and figures (user decision,
# 2026-12-11): the 7 Projection models (2-8 dims, built on top of other representations) are left out.
# Pairs already computed for them stay cached in the pair table file.
SUBTASKS = ("Featurization",)

# Main figure (x07_representation_overlap): 2 x 2 square panels at stylia's full print width (180 mm,
# the "A4 width" of x05). a = clustered heatmap at FIG_K; b = row spread of a; c = partners of
# FIG_B_REFERENCE; d = t-SNE map.
FIG_K = 1000  # user decision 2026-12-11: top 1,000 neighbours in every panel (was 10,000)
# Panel c: per-query shared neighbours between this model and its FIG_B_TOP closest partners.
FIG_B_REFERENCE = "eos4wt0"  # morgan-binary-fps
FIG_GAP = 0.03  # width of the empty middle column, relative to a panel (was 0.15; narrowed 2026-12-11)
FIG_B_TOP = None  # panel c: number of partners shown (None = every other model; was 25 until 2026-12-11)
partners_path = os.path.join(output_dir, f"x07_partners_{FIG_B_REFERENCE}_k{FIG_K}.csv")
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
    subtask = load_airtable_metadata(verbose=False).set_index("Identifier")["Subtask"]
    keep = models["model_id"].map(subtask).isin(SUBTASKS)
    return models[keep].reset_index(drop=True)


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


def optimal_order(matrix: pd.DataFrame) -> list[str]:
    """Average-linkage order of models on -log10(overlap), outliers first.

    The distance is the one the t-SNE map uses, so a's blocks match d's groups. Optimal leaf
    ordering (Bar-Joseph et al., Bioinformatics 2001) first flips the tree's branches so that
    neighbouring rows are as similar as possible; the tree is then ladderised: at every split
    the smaller branch goes first, so models that join the tree late (the outliers) sit at the
    top rather than at both ends (user request, 2026-12-11). Equal-sized branches keep the
    optimal order. The tree itself is never changed, only the order of its branches.
    """
    dist = -np.log10(matrix.to_numpy())
    np.fill_diagonal(dist, 0.0)
    condensed = squareform(dist, checks=False)
    tree = to_tree(optimal_leaf_ordering(linkage(condensed, "average"), condensed))

    def leaves(node) -> list[int]:
        if node.is_leaf():
            return [node.id]
        first, second = node.get_left(), node.get_right()
        if second.get_count() < first.get_count():
            first, second = second, first
        return leaves(first) + leaves(second)

    return list(matrix.index[leaves(tree)])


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
    """Per-query shared-neighbour counts (panel c), written to ``partners_path``.

    For FIG_B_REFERENCE and its FIG_B_TOP partners with the highest mean shared fraction at FIG_K,
    one column per partner and one row per query: how many of the query's top-FIG_K neighbours the
    two models share. A query with an empty slot in either list is NaN (as in the pair table), so
    each column's mean is the pair table's mean_k{FIG_K} x FIG_K. Skipped when the file already
    holds exactly these partners.
    """
    col = f"mean_k{FIG_K}"
    pairs = table[(table["model_a"] == FIG_B_REFERENCE) | (table["model_b"] == FIG_B_REFERENCE)]
    partner = np.where(pairs["model_a"] == FIG_B_REFERENCE, pairs["model_b"], pairs["model_a"])
    ranked = pd.Series(pairs[col].to_numpy(), index=partner).sort_values(ascending=False)
    top = list(ranked.index if FIG_B_TOP is None else ranked.index[:FIG_B_TOP])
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
    """t-SNE coordinates of the models (panel d), written to ``tsne_path``.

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
    """The 2 x 2 main figure: a = heatmap at FIG_K, rows clustered (optimal leaf order, outliers first); b = row spread of a; c = per-query
    shared neighbours of FIG_B_REFERENCE's top partners; d = t-SNE map of the models."""
    ids = sorted(set(table["model_a"]) | set(table["model_b"]))  # labelled by ID in every panel
    # Rows of a and b follow average-linkage clustering with optimal leaf ordering, ladderised so
    # the outliers come first (user choices, 2026-12-11; briefly sorted by median overlap).
    full = pair_matrix(table, FIG_K, ids)
    order = optimal_order(full)
    m = full.loc[order, order]
    # Panel a is labelled by Ersilia model ID (eos...), not slug: shorter and unambiguous.
    m.index = m.columns = order
    print(f"Panel a: {m.shape[0]} x {m.shape[1]} models")

    # A narrow empty middle column keeps a's and c's labels clear of b's and d's (as before).
    fig, axs = stylia.create_figure(2, 3, width=1.0, height=0.8, width_ratios=[1, FIG_GAP, 1])
    ax = axs.next()
    # a labels the even rows on its left, b the odd rows on its right: one set of labels shared.
    OverlapHeatmap(m, FIG_K, ax=ax, annotate=False, label_sides=("left",))
    panel_letter(ax, "a")
    ax_a = ax
    # Panel b spans the gap column too (user request, 2026-12-11): it has no left labels, so it can
    # fill row 1 up to a's frame. Its height is matched to a's below, so the rows still line up.
    gs = ax.get_gridspec()
    axs.next().remove()
    axs.next().remove()
    ax = stylia.figure.figure.stylize(fig.add_subplot(gs[0, 1:]))
    row_distributions(ax, m, FIG_K, label_sides=("right",))
    stylia.label(ax, xlabel=f"Average shared neighbours with the other models (of top {FIG_K:,})",
                 ylabel="")
    panel_letter(ax, "b")
    ax_b = ax
    # Row 2 mirrors row 1 (user choice, 2026-12-11): c spans the first column and the gap, as wide
    # as b; d takes the last column, as wide as a. Outer edges line up (a with c on the left, b with
    # d on the right) and every frame in a row has the same height.
    axs.next().remove()
    axs.next().remove()
    axs.next().remove()
    ax = stylia.figure.figure.stylize(fig.add_subplot(gs[1, :2]))
    partner_boxes(ax, pd.read_csv(partners_path), {}, FIG_K)
    stylia.label(ax, xlabel="", ylabel=f"Shared neighbours with {FIG_B_REFERENCE} (of top {FIG_K:,})")
    panel_letter(ax, "c")
    ax_c = ax
    ax = stylia.figure.figure.stylize(fig.add_subplot(gs[1, 2]))
    coords = pd.read_csv(tsne_path)
    coords["signal"] = coords["signal"].map(representation_signal_group)  # one Biology group
    # Shaded regions and ID call-outs on the map (user requests, 2026-12-11): the 3-D descriptors
    # (shape and pharmacophore) and the Chemical Checker signatures; the two Morgan fingerprints.
    config = pd.read_csv(os.path.join(config_dir, REPRESENTATION_METRICS_FILE)).drop_duplicates("model_id").set_index("model_id")
    shape_ids = coords.loc[coords["signal"] == "Shape and pharmacophore", "model_id"]
    cc_ids = config.index[config["family"] == "ChemicalChecker"]
    # The three physicochemical models that sit together (user request, 2026-12-11); the fourth,
    # eos4djh (22 descriptors), sits apart and is left out of the shaded area.
    physchem_ids = ["eos8a4x", "eos6m4j", "eos9o72"]
    highlights = [(shape_ids, REPRESENTATION_SIGNAL_COLORS["Shape and pharmacophore"], "3D", (6, 12)),
                  (cc_ids, hue("silver"), "CC\nsignatures", (10, 8)),
                  (physchem_ids, REPRESENTATION_SIGNAL_COLORS["Physicochemistry"], "Physicochemistry",
                   (-4, 14))]
    # Morgan counts, Morgan binary and MACAW (small, partly hidden next to the Morgan binary);
    # MACAW's line curves the other way (user request, 2026-12-11).
    # Plus the two models at the top of a and b, the strongest outliers (user request, 2026-12-11).
    callouts = {"eos5axz": (22, 14), "eos4wt0": (24, -3), "eos4ywv": (8, -11, -0.3),
                "eos80k1": (14, -5), "eos7jur": (2, 10)}
    model_map(ax, coords, highlights=highlights, callouts=callouts)
    stylia.label(ax, xlabel="t-SNE 1", ylabel="t-SNE 2")
    panel_letter(ax, "d")
    ax_d = ax
    # Square panels (a, d) hug the outer edge of their cell; the wide ones (b, c) take the square
    # panel's drawn height. Repeated because each tight_layout pass shifts the panels slightly.
    ax_a.set_anchor("W")
    ax_c.set_anchor("W")
    ax_b.set_anchor("E")
    ax_d.set_anchor("E")
    for _ in range(3):
        matplotlib.pyplot.tight_layout()
        for wide in (ax_b, ax_c):
            wide.set_box_aspect(None)
        fig.canvas.draw()
        ax_b.set_box_aspect(ax_a.get_window_extent().height / ax_b.get_window_extent().width)
        ax_c.set_box_aspect(ax_d.get_window_extent().height / ax_c.get_window_extent().width)
        fig.canvas.draw()
    # Close the gaps (user request, 2026-12-11): the square panels cannot widen, so after the last
    # layout pass b is moved to start just right of a's frame and c to end just left of d's y label,
    # both keeping the square panels' height. No tight_layout after this (it would undo the move),
    # so the figure is saved with plain savefig below.
    renderer = fig.canvas.get_renderer()
    pa, pb = ax_a.get_position(), ax_b.get_position()
    pc, pdd = ax_c.get_position(), ax_d.get_position()
    # One gap for both rows, wide enough for d's y label, so b and c come out the same width.
    d_left = ax_d.get_tightbbox(renderer).transformed(fig.transFigure.inverted()).x0
    gap = max(0.15 * pa.width, pdd.x0 - d_left + 0.05 * pa.width)
    for wide in (ax_b, ax_c):
        wide.set_box_aspect(None)
    ax_b.set_position([pa.x1 + gap, pa.y0, pb.x1 - (pa.x1 + gap), pa.height])
    ax_c.set_position([pc.x0, pdd.y0, pdd.x0 - gap - pc.x0, pdd.height])
    fig.canvas.draw()
    # b's x tick labels and x label sit at the same heights as those of a's colour bar (user
    # request, 2026-12-11): b's tick pad is widened by the offset between the two rows of numbers.
    cax = ax_a.child_axes[0]
    offset_px = (ax_b.xaxis.get_ticklabels()[0].get_window_extent(renderer).y1
                 - cax.xaxis.get_ticklabels()[0].get_window_extent(renderer).y1)
    pad = ax_b.xaxis.get_major_ticks()[0].get_pad()
    ax_b.tick_params(axis="x", pad=pad + offset_px * 72 / fig.dpi)
    fig.canvas.draw()
    cbar_label = cax.xaxis.label
    y_fig = cbar_label.get_window_extent(renderer).y0
    ax_b.xaxis.set_label_coords(0.5, ax_b.transAxes.inverted().transform((0, y_fig))[1])
    ax_b.xaxis.label.set_va("bottom")
    fig.canvas.draw()
    # Letters sit the same absolute distance left of every frame: the default offset is a fraction
    # of the panel width, which would push b's and c's letters further out than a's and d's.
    square = ax_a.get_window_extent().width
    for name, axis in zip("abcd", (ax_a, ax_b, ax_c, ax_d)):
        for t in [t for t in axis.texts if t.get_text() == name]:
            t.remove()
        e = axis.get_window_extent()
        panel_letter(axis, name, x=-0.12 * square / e.width)
        print(f"panel {name}: x {e.x0:.0f}-{e.x1:.0f}, y {e.y0:.0f}-{e.y1:.0f} px")
    for d in ("png", "pdf"):
        os.makedirs(os.path.join(output_dir, d), exist_ok=True)
        # stylia.save_figure's settings without its tight_layout (see above).
        fig.savefig(os.path.join(output_dir, d, f"{NAME}.{d}"), dpi=600, transparent=False,
                    bbox_inches="tight")
    matplotlib.pyplot.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--refresh", action="store_true", help="Recompute every pair.")
    parser.add_argument("--exploratory", action="store_true",
                        help="Also redraw the exploratory per-k panels (~30 s; off by default).")
    args = parser.parse_args()
    table = update_pair_table(args.refresh)
    if args.exploratory:
        save_figures(table)
    write_partner_overlaps(table)
    write_tsne(table)
    save_main_figure(table)
    print(f"Pair table: {pairs_path} ({len(table)} pairs)")


if __name__ == "__main__":
    main()
