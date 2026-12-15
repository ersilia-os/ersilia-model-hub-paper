"""Supplementary figure: molecular weight and logP against the ChEMBL antimicrobial models and the Model Hub.

Four panels, one PDF/PNG (A4 width):

    a   MW against LazyQSAR score, one panel per ChEMBL pathogen model (15, 2 x 8 grid). For each score bin a
        circle at the median MW (area by the bin's number of compounds, log scale) and a line from the 5th to
        the 95th percentile; rho (upper left) is the Spearman of score and MW over the whole library. The
        16th slot shows the MW distribution of the reference library. The dot-size legend (10^3 to 10^6
        compounds) sits to the right of the shared 'LazyQSAR scores' label under b.
    b   the same for Crippen logP.
    c   every Model Hub annotation model's strongest Spearman with MW (largest |rho| over its columns, sign
        kept), coloured by subtask, sorted; a dark grey line marks the mean over the columns of models with
        more than one; circles above mark the 15 ChEMBL models (colours of a and b); dashed grey lines split
        off the bars beyond rho = +-0.5; a few bars are outlined and labelled.
    d   the same for logP.

Score bins (``EDGES``) are the LazyQSAR rank markers: 0.25 (beats half of the 50K reference), 0.5 (90%),
0.65 (99%, the decision cutoff) and 0.75 (99.9%); left-closed, the last bin includes 1.0. The ChEMBL models
use their consensus score; the three with a single sub-model (no consensus) use their only column,
chembl_dose_response_0, and carry an asterisk in a and b. In c and d they count as single-column models.

Models in c and d: every model step 19 pairs with the reference column, projection models left out. The
model owning the panel's reference column is left out (its bar would be an artificial self-match: eos3b5e in
c; eos7m30 in d). The owner of the other panel's reference is kept with that column only (c: eos7m30 as logP,
whose molecular_weight column is identical to MW; d: eos3b5e as MW). Both panels show 128 models.

Data
----
The summaries are computed once from step 18's endpoint cache (MW, logP and the scores over the 1,355,109
compounds) and step 19's ``endpoint_pairs_slim.csv.gz``, and written to the output folder; the figure is
drawn from these CSVs only. ``--refresh`` recomputes them.

Requires steps 18 and 19, and the Airtable snapshot in ``config/``. Pathogen colours are the Figure 2 hues,
rebuilt from step 03's ``dataset_sizes.csv``, so step 03 must have run. Arial is read from the system fonts.

Usage
-----
    python x05_endpoint_analysis.py [--refresh]

Outputs
-------
    output/x05_endpoint_analysis/x05_property_bins.csv        (a, b: per model, property and bin)
    output/x05_endpoint_analysis/x05_library_histograms.csv   (a, b: reference-library histograms)
    output/x05_endpoint_analysis/x05_model_correlations.csv   (c, d: per model)
    output/x05_endpoint_analysis/png/x05_endpoint_analysis.png (600 dpi)
    output/x05_endpoint_analysis/pdf/x05_endpoint_analysis.pdf (vector, fonts embedded)
"""

import argparse
import os
import sys

import matplotlib

matplotlib.use("Agg")
import numpy as np
import pandas as pd
import stylia
from matplotlib.colors import to_rgb
from matplotlib.offsetbox import AnnotationBbox, DrawingArea, HPacker, TextArea
from matplotlib.patches import Circle, Rectangle
from matplotlib.transforms import Bbox, offset_copy

root = os.path.dirname(os.path.abspath(__file__))
sys.path.append(os.path.join(root, "..", "src"))

from airtable_utils import load_airtable_metadata
from default import ERSILIA_MODEL_IDS, SUBTASK_DISPLAY
from plotting_colors import SUBTASK_COLORS, pathogen_activity_colors

NAME = "x05_endpoint_analysis"
cache_dir = os.path.join(root, "..", "data", "processed", "isaura_endpoint_cache")
pairs_path = os.path.join(
    root, "..", "output", "19_endpoint_pairs", "endpoint_pairs_slim.csv.gz"
)
dataset_sizes_path = os.path.join(
    root, "..", "output", "03_chembl_models_performance", "dataset_sizes.csv"
)
output_dir = os.path.join(root, "..", "output", NAME)
png_dir = os.path.join(output_dir, "png")
pdf_dir = os.path.join(output_dir, "pdf")
for d in (output_dir, png_dir, pdf_dir):
    os.makedirs(d, exist_ok=True)
bins_path = os.path.join(output_dir, "x05_property_bins.csv")
hist_path = os.path.join(output_dir, "x05_library_histograms.csv")
corr_path = os.path.join(output_dir, "x05_model_correlations.csv")

# --- data definitions ---------------------------------------------------------------------------------------------
CHEMBL_MODELS = sorted(ERSILIA_MODEL_IDS.values())
FEATURES = {  # property -> (model, column, y label in a/b)
    "MW": ("eos3b5e", "mol_weight", "MW / Da"),
    "logP": ("eos7m30", "logp", "LogP"),
}
EDGES = np.array([0, 0.25, 0.5, 0.65, 0.75, 1.0])  # LazyQSAR rank markers
BIN_LABELS = ["<0.25", "0.25-0.5", "0.5-0.65", "0.65-0.75", ">=0.75"]
TICK_LABELS = ["<0.25", "0.25-0.5", "0.5-0.65", "0.65-0.75", "≥0.75"]
LIBRARY_HIST_BINS = 60
BAR_PANELS = {  # panel -> (reference property, y label, the other panel's reference property)
    "c": ("MW", "ρ with MW", "logP"),
    "d": ("logP", "ρ with LogP", "MW"),
}
MIRROR_TOL = 1e-3  # |max| and |min| closer than this = a column and its reversed copy (see model_correlations)
RHO_SPLIT = (
    0.5  # c and d: dashed vertical lines separate the bars with |strongest rho| >= this
)

# --- layout (mm, or stylia's 180 mm print width) --------------------------------------------------------------------
N_ROWS, N_COLS = 2, 8  # a and b each
EMPTY_SLOT = (
    0,
    7,
)  # (row, column) of each block holding the library histogram: 16 slots, 15 pathogens
GRID_MM = 0.85 * 0.54 * 0.45 * 297  # the a + b grid, about 61 mm
LABELS_MM, C_MM, D_MM = (
    11,
    1.1 * 35,
    1.1 * 35,
)  # under the grid: b's tick labels and x label, then c, then d
CD_HEIGHT = (
    2 * N_ROWS * (LABELS_MM + C_MM + D_MM) / GRID_MM
)  # the bottom block, in panel heights
FIG_WIDTH = 1.0
FIG_HEIGHT = (GRID_MM + LABELS_MM + C_MM + D_MM) / 180
RHO_INSET = 2.5  # points: rho text from the top and the left axis
XLABEL_SIZE = stylia.FONTSIZE + 1  # the single 'LazyQSAR scores' label
N_RANGE = (
    1e3,
    1e6,
)  # compounds per dot mapped to the smallest and largest marker, log scale
SIZE_RANGE = (4, 40)  # marker area, points^2
SIZE_LEGEND_GAP = 18  # points between the 'LazyQSAR scores' label and the dot-size legend
BAR_WIDTH = 0.8
MARK_CIRCLE_SIZE = 9  # points^2, circles above c and d marking the ChEMBL models
LONG_LABEL = 20  # characters: longer bar labels are split over two lines

# Bars labelled in c and d: model -> (label, (bar offset, rho) of the label box[, line from rho = 0]). Boxes sit
# in empty parts of the panel; a label on the other side of zero from its bar is joined from rho = 0.
HIGHLIGHTS = {
    "c": {
        "eos96f4": ("Molecular complexity", (2, -0.85), True),
        "eos7a45": ("Price", (43, -0.2), True),
        "eos7m30": ("LogP", (6, 0.66)),
        "eos22io": ("Plasma protein binding", (-4, 0.84)),
        "eos11sm": ("Antibiotic resemblance", (4, 0.36)),
        "eos4n4d": ("Gram-negative accumulation", (-3, 0.76)),
        "eos8451": ("Water solubility", (-44, -0.62)),
        "eos3ev6": ("CYP3A4 metabolism", (10, -0.45), True),
    },
    "d": {
        "eos22io": ("Plasma protein binding", (1, -0.72), True),
        "eos85a3": ("Lipophilicity", (24, -0.36), True),
        "eos3b5e": ("MW", (6, 0.8)),
        "eos4n4d": ("Gram-negative accumulation", (0.5, 0.76)),
        "eos1amr": ("Blood–brain barrier", (2, -0.5)),
        "eos3lyd": ("Gram-negative efflux avoidance", (-8, 0.3), True),
        "eos8bpb": ("E. coli efflux", (4, 0.9)),
        "eos3ev6": ("CYP3A4 metabolism", (16, 0.8)),
    },
}


# =====================================================================================================================
# Summaries (computed once, cached as CSV)
# =====================================================================================================================
def cached_column(table: pd.DataFrame, model: str, column: str) -> np.ndarray:
    """One cached endpoint of step 18, in reference-library order, as float64."""
    row = table[
        (table["model_id"] == model)
        & (table["endpoint"] == column)
        & (table["use"].astype(str) == "True")
    ]
    if len(row) != 1:
        sys.exit(
            f"ERROR: {model}:{column} is not a used endpoint of step 18's cache. Run 18_endpoint_cache.py."
        )
    return np.load(os.path.join(cache_dir, row["file"].iloc[0])).astype(float)


def score_column(table: pd.DataFrame, model: str) -> str:
    """The consensus score of a ChEMBL model, or its only sub-model when it has no consensus."""
    cols = set(
        table.loc[
            (table["model_id"] == model) & (table["use"].astype(str) == "True"),
            "endpoint",
        ]
    )
    return "consensus_score" if "consensus_score" in cols else "chembl_dose_response_0"


def compute_property_summaries(meta: pd.DataFrame) -> None:
    """a and b: per ChEMBL model, property and score bin, the count and percentiles of the property, plus the
    Spearman of score and property over the library; and the library histogram of each property."""
    table = pd.read_csv(
        os.path.join(cache_dir, "endpoints_all.csv"),
        keep_default_na=False,
        na_values=[""],
    )
    props = {name: cached_column(table, m, c) for name, (m, c, _) in FEATURES.items()}
    rows = []
    for m in CHEMBL_MODELS:
        endpoint = score_column(table, m)
        score = cached_column(table, m, endpoint)
        for name, prop in props.items():
            ok = ~np.isnan(score) & ~np.isnan(prop)
            rho = float(pd.Series(score[ok]).rank().corr(pd.Series(prop[ok]).rank()))
            bin_id = np.minimum(np.digitize(score[ok], EDGES) - 1, len(EDGES) - 2)
            for i, label in enumerate(BIN_LABELS):
                v = prop[ok][bin_id == i]
                q = np.percentile(v, [5, 25, 50, 75, 95]) if len(v) else [np.nan] * 5
                rows.append(
                    {
                        "feature": name,
                        "model": m,
                        "pathogen": meta.loc[m, "Target Organism"],
                        "endpoint": endpoint,
                        "bin": label,
                        "center": i,
                        "n": len(v),
                        "p5": q[0],
                        "q1": q[1],
                        "median": q[2],
                        "q3": q[3],
                        "p95": q[4],
                        "spearman_all": rho,
                    }
                )
    summary = pd.DataFrame(rows)
    summary.to_csv(bins_path, index=False)

    # Library histograms over the shared y range of each property's panels: every bin's p5-p95 and the full
    # library range, plus headroom above for the rho text.
    hist_rows = []
    for name, prop in props.items():
        s = summary[summary["feature"] == name]
        lo, hi = (
            min(s["p5"].min(), np.nanmin(prop)),
            max(s["p95"].max(), np.nanmax(prop)),
        )
        ylim = (lo - 0.04 * (hi - lo), hi + 0.22 * (hi - lo))
        counts, edges = np.histogram(
            prop[~np.isnan(prop)], bins=LIBRARY_HIST_BINS, range=ylim
        )
        hist_rows += [
            {
                "feature": name,
                "bin_lo": a,
                "bin_hi": b,
                "count": int(c),
                "n_library": len(prop),
            }
            for a, b, c in zip(edges[:-1], edges[1:], counts)
        ]
    pd.DataFrame(hist_rows).to_csv(hist_path, index=False)


def model_correlations(
    pairs: pd.DataFrame, meta: pd.DataFrame, endpoint: str, cross_endpoint: str
) -> pd.DataFrame:
    """c and d: per model paired with ``endpoint`` in step 19 (rules in the module docstring), the mean, min and
    max Spearman with it over the model's columns, the number of columns, and the strongest (largest |rho|, sign
    kept). Columns with no Spearman (constant on the library) are left out."""
    a = pairs.loc[
        pairs["endpoint_a"] == endpoint, ["endpoint_b", "model_b", "spearman"]
    ]
    b = pairs.loc[
        pairs["endpoint_b"] == endpoint, ["endpoint_a", "model_a", "spearman"]
    ]
    cols = ["endpoint", "model", "spearman"]
    t = pd.concat([a.set_axis(cols, axis=1), b.set_axis(cols, axis=1)]).dropna(
        subset=["spearman"]
    )
    t = t[t["model"].map(meta["Subtask"]) != "Projection"]
    t = t[t["model"] != endpoint.split(":")[0]]
    cross_model = cross_endpoint.split(":")[0]
    t = t[(t["model"] != cross_model) | (t["endpoint"] == cross_endpoint)]
    # ChEMBL models: their consensus score only (the three without one keep their only column)
    has_consensus = set(t.loc[t["endpoint"].str.endswith(":consensus_score"), "model"])
    chembl = t["model"].isin(CHEMBL_MODELS)
    t = t[
        ~chembl
        | ~t["model"].isin(has_consensus)
        | t["endpoint"].str.endswith(":consensus_score")
    ]
    g = t.groupby("model")["spearman"]
    out = pd.DataFrame(
        {"mean": g.mean(), "max": g.max(), "min": g.min(), "n_endpoints": g.size()}
    )
    # the bar and the sort key; the signed maximum would hide strong negative correlations. A model that also
    # publishes a reversed copy of a column (eos8bpb: efflux_score and efflux_percentile, "higher = less efflux")
    # has |max| and |min| equal up to rounding; the sign is then an accident of the 6th decimal, so the column
    # in its native direction (the positive one) is kept.
    native = out["max"].abs() >= out["min"].abs() - MIRROR_TOL
    out["strongest"] = np.where(native, out["max"], out["min"])
    return out.sort_values("strongest", ascending=False).reset_index()


def compute_model_correlations(meta: pd.DataFrame) -> None:
    pairs = pd.read_csv(
        pairs_path,
        usecols=["endpoint_a", "model_a", "endpoint_b", "model_b", "spearman"],
    )
    ref = {name: f"{m}:{c}" for name, (m, c, _) in FEATURES.items()}
    frames = []
    for panel, (prop, _, cross) in BAR_PANELS.items():
        per_model = model_correlations(pairs, meta, ref[prop], ref[cross])
        per_model.insert(0, "panel", panel)
        per_model.insert(1, "reference", ref[prop])
        per_model["subtask"] = per_model["model"].map(meta["Subtask"])
        frames.append(per_model)
    pd.concat(frames).to_csv(corr_path, index=False)


# =====================================================================================================================
# Figure
# =====================================================================================================================
def dot_size(n):
    """Marker area for a dot of n compounds: linear in log10(n) between N_RANGE, clipped."""
    lo, hi = np.log10(N_RANGE)
    frac = np.clip((np.log10(np.asarray(n, float)) - lo) / (hi - lo), 0, 1)
    return SIZE_RANGE[0] + frac * (SIZE_RANGE[1] - SIZE_RANGE[0])


def short_name(pathogen: str) -> str:
    """'M. tuberculosis'; a genus with 'spp' stays in full ('Campylobacter spp')."""
    genus, species = pathogen.split(" ", 1)
    return pathogen if species == "spp" else f"{genus[0]}. {species}"


def plot_ranges(ax, g, title, ylabel, show_y, color, ylim):
    rho = g["spearman_all"].iloc[0]
    g = g[g["n"] > 0]
    ax.vlines(g["center"], g["p5"], g["p95"], color=color)
    ax.scatter(g["center"], g["median"], s=dot_size(g["n"]), color=color, zorder=3)
    ax.set_xlim(-0.6, len(BIN_LABELS) - 0.4)
    ax.set_ylim(*ylim)
    ax.set_xticks(range(len(BIN_LABELS)))
    ax.tick_params(
        labelbottom=False, labelleft=show_y
    )  # shared axes: tick labels only on the outer panels
    trans = offset_copy(
        ax.transAxes, fig=ax.figure, x=RHO_INSET, y=-RHO_INSET, units="points"
    )
    ax.text(
        0,
        1,
        f"ρ = {rho:.2f}",
        transform=trans,
        ha="left",
        va="top",
        fontsize=stylia.FONTSIZE_SMALL,
    )
    stylia.label(ax, xlabel="", ylabel=ylabel, title=title)


def plot_library(ax, hist):
    """Reference-library distribution as a horizontal histogram, on the y scale of the pathogen panels."""
    ax.barh(
        hist["bin_lo"],
        hist["count"],
        height=hist["bin_hi"] - hist["bin_lo"],
        align="edge",
        color=stylia.NamedColors().silver,
    )
    ax.set_ylim(hist["bin_lo"].min(), hist["bin_hi"].max())
    ax.set_xticks([])
    ax.tick_params(labelleft=False)
    stylia.label(
        ax,
        xlabel="",
        ylabel="",
        title=f"Ref. library ({hist['n_library'].iloc[0] / 1e6:.2f}M)",
    )


def size_legend(anchor):
    """Grey dots for 10^3 to 10^6 compounds on the scale of dot_size, in one row to the right of `anchor` (the
    'LazyQSAR scores' label), out of the layout."""
    grey = stylia.NamedColors().silver
    size = stylia.FONTSIZE_SMALL
    items = [TextArea("N. compounds", textprops={"fontsize": size})]
    for e in (3, 4, 5, 6):
        diameter = float(np.sqrt(dot_size(10**e)))  # scatter marker area s is diameter^2, in points
        dot = DrawingArea(diameter, diameter)
        dot.add_artist(Circle((diameter / 2, diameter / 2), diameter / 2, color=grey, linewidth=0))
        items.append(
            HPacker(children=[dot, TextArea(f"$10^{e}$", textprops={"fontsize": size})], pad=0, sep=1.5,
                    align="center")
        )
    box = AnnotationBbox(
        HPacker(children=items, pad=0, sep=6, align="center"),
        xy=(1, 0.5),
        xycoords=anchor,
        xybox=(SIZE_LEGEND_GAP, 0),
        boxcoords="offset points",
        box_alignment=(0, 0.5),
        frameon=False,
    )
    anchor.axes.add_artist(box)
    box.set_in_layout(False)


def manual_xaxis(ax):
    """Tick labels of the bottom data row, as text kept out of stylia's tight_layout: as real tick labels,
    tight_layout would take their depth as the gap between every pair of rows and squash all panels."""
    pad = (
        matplotlib.rcParams["xtick.major.size"] + matplotlib.rcParams["xtick.major.pad"]
    )
    size = matplotlib.rcParams["xtick.labelsize"]
    trans = offset_copy(ax.get_xaxis_transform(), fig=ax.figure, y=-pad, units="points")
    for i, lab in enumerate(TICK_LABELS):
        ax.text(
            i,
            0,
            lab,
            transform=trans,
            rotation=90,
            ha="center",
            va="top",
            fontsize=size,
        ).set_in_layout(False)


def row_xlabel(row_axes, xlabel):
    """One x label centred under a row of panels, below their rotated tick labels, out of the layout; placed
    from the panels' extent at draw time, so it follows stylia's tight_layout."""
    pad = (
        matplotlib.rcParams["xtick.major.size"] + matplotlib.rcParams["xtick.major.pad"]
    )
    depth = (
        pad
        + 0.5
        * matplotlib.rcParams["xtick.labelsize"]
        * max(len(t) for t in TICK_LABELS)
        + 2
    )

    def extent(renderer):
        return Bbox.union([a.get_window_extent(renderer) for a in row_axes])

    label = row_axes[0].annotate(
        xlabel,
        xy=(0.5, 0),
        xycoords=extent,
        xytext=(0, -depth),
        textcoords="offset points",
        ha="center",
        va="top",
        fontsize=XLABEL_SIZE,
    )
    label.set_in_layout(False)
    return label


def panel_letter(ax, letter, x=-0.3, y=1.2):
    ax.text(
        x,
        y,
        letter,
        transform=ax.transAxes,
        ha="left",
        va="bottom",
        fontweight="bold",
        fontsize=stylia.FONTSIZE_BIG,
    )


def plot_bars(ax, per_model, meta, pathogen_color, ylabel, xlabel, legend):
    """Bars to each model's strongest rho, coloured by subtask; mean line for models with several columns."""
    grey = stylia.NamedColors().silver
    dark_grey = tuple(0.55 * np.array(to_rgb(grey)))  # stylia has no darken option
    lw = matplotlib.rcParams["axes.linewidth"]
    x = np.arange(len(per_model))
    multi = (per_model["n_endpoints"] > 1).to_numpy()
    subtask = per_model["subtask"].map(lambda t: SUBTASK_DISPLAY.get(t, t))
    ax.bar(
        x,
        per_model["strongest"],
        width=BAR_WIDTH,
        color=[SUBTASK_COLORS[t] for t in subtask],
        zorder=2,
    )
    ax.hlines(
        per_model.loc[multi, "mean"],
        x[multi] - BAR_WIDTH / 2,
        x[multi] + BAR_WIDTH / 2,
        color=dark_grey,
        zorder=4,
    )
    if legend:
        present = [t for t in SUBTASK_COLORS if t in set(subtask)]
        handles = [
            Rectangle(
                (0, 0),
                1,
                1,
                color=SUBTASK_COLORS[t],
                label=f"{t} ({int((subtask == t).sum())})",
            )
            for t in present
        ]
        ax.legend(
            handles=handles,
            loc="upper right",
            bbox_to_anchor=(1, -0.03),
            ncol=len(present),
            frameon=False,
            fontsize=stylia.FONTSIZE_SMALL,
            borderpad=0,
            handlelength=1,
            handletextpad=0.4,
            columnspacing=1.2,
        )
    ax.axhline(0, color="black", linewidth=lw, zorder=5)
    strongest = per_model["strongest"].to_numpy()
    for xv in (
        np.sum(strongest >= RHO_SPLIT) - 0.5,
        len(strongest) - np.sum(strongest <= -RHO_SPLIT) - 0.5,
    ):
        ax.axvline(xv, color=grey, linestyle="--", linewidth=lw, zorder=5)
    for i, m in enumerate(per_model["model"]):
        if m in CHEMBL_MODELS:
            ax.scatter(
                [i],
                [1.06],
                transform=ax.get_xaxis_transform(),
                s=MARK_CIRCLE_SIZE,
                color=pathogen_color[meta.loc[m, "Target Organism"]],
                linewidth=0,
                clip_on=False,
                zorder=6,
            )
    ax.set_xlim(-0.8, len(per_model) - 0.2)
    ax.set_ylim(-1, 1)
    ax.set_xticks([])
    stylia.label(ax, xlabel=xlabel, ylabel=ylabel)


def highlight_bar(ax, per_model, model, label, text_xy, from_zero=False):
    """Black outline around one bar and a boxed label 'label, rho = X' at text_xy (bar offset, rho), joined to
    the bar's end, or to rho = 0 when the label sits on the other side of zero."""
    i = int(np.flatnonzero(per_model["model"].to_numpy() == model)[0])
    rho = float(per_model.loc[i, "strongest"])
    lw = matplotlib.rcParams["axes.linewidth"]
    ax.bar(
        [i],
        [rho],
        width=BAR_WIDTH,
        fill=False,
        edgecolor="black",
        linewidth=lw,
        zorder=6,
    )
    dx, y = text_xy
    value = f"ρ = {rho:.2f}".replace("-", "−")
    text = f"{label}\n{value}" if len(label) > LONG_LABEL else f"{label}, {value}"
    ax.annotate(
        text,
        xy=(i, 0 if from_zero else rho),
        xytext=(i + dx, y),
        multialignment="center",
        ha="left" if dx > 0 else "right",
        va="center",
        fontsize=stylia.FONTSIZE_SMALL,
        zorder=7,
        bbox={
            "boxstyle": "round,pad=0.25",
            "facecolor": "white",
            "edgecolor": "black",
            "linewidth": lw,
        },
        arrowprops={
            "arrowstyle": "-",
            "color": "black",
            "linewidth": lw,
            "shrinkA": 0,
            "shrinkB": 0,
        },
    )


def make_figure(meta: pd.DataFrame) -> None:
    summary = pd.read_csv(bins_path)
    hists = pd.read_csv(hist_path)
    corr = pd.read_csv(corr_path)

    order = sorted(CHEMBL_MODELS, key=lambda m: meta.loc[m, "Target Organism"])
    # One pathogen reads as one colour across the manuscript: the Figure 2 hues (step 03), reproduced from its
    # per-pathogen dataset counts, as steps 05 and 17 do.
    sizes = pd.read_csv(dataset_sizes_path)
    code_color = pathogen_activity_colors(sizes.groupby("pathogen").size().to_dict())
    pathogen_color = {
        meta.loc[model, "Target Organism"]: code_color[code] for code, model in ERSILIA_MODEL_IDS.items()
    }

    fig, axs = stylia.create_figure(
        2 * N_ROWS + 1,
        N_COLS,
        width=FIG_WIDTH,
        height=FIG_HEIGHT,
        height_ratios=[1] * (2 * N_ROWS) + [CD_HEIGHT],
    )
    bottom, last_row_axes = [], []
    for r in range(2 * N_ROWS + 1):
        for col in range(N_COLS):
            ax = axs.next()
            if r == 2 * N_ROWS:
                bottom.append(ax)
                continue
            block, row = divmod(r, N_ROWS)
            name = "MW" if block == 0 else "logP"
            hist = hists[hists["feature"] == name]
            ylim = (hist["bin_lo"].min(), hist["bin_hi"].max())
            if (row, col) == EMPTY_SLOT:
                plot_library(ax, hist)
                continue
            slot = row * N_COLS + col
            m = order[
                slot - (slot > EMPTY_SLOT[0] * N_COLS + EMPTY_SLOT[1])
            ]  # reading order, skip the empty slot
            pathogen = meta.loc[m, "Target Organism"]
            g = summary[(summary["feature"] == name) & (summary["model"] == m)]
            star = "*" if g["endpoint"].iloc[0] != "consensus_score" else ""
            plot_ranges(
                ax,
                g,
                short_name(pathogen) + star,
                FEATURES[name][2] if col == 0 else "",
                col == 0,
                pathogen_color[pathogen],
                ylim,
            )
            if block == 1 and row == N_ROWS - 1:
                manual_xaxis(ax)
                last_row_axes.append(ax)
            if row == 0 and col == 0:
                panel_letter(ax, "a" if block == 0 else "b")
    size_legend(row_xlabel(last_row_axes, "LazyQSAR scores"))

    # c and d: the bottom row's cells are replaced by two full-width rows, below the space for b's labels.
    gs = bottom[0].get_subplotspec().get_gridspec()
    for ax in bottom:
        ax.remove()
    sub = gs[2 * N_ROWS, :].subgridspec(
        3, 1, height_ratios=[LABELS_MM, C_MM, D_MM], hspace=0.45
    )
    for j, (panel, (_, ylabel, _)) in enumerate(BAR_PANELS.items()):
        ax = fig.add_subplot(sub[j + 1, 0])
        per_model = corr[corr["panel"] == panel].reset_index(drop=True)
        xlabel = (
            ""
            if panel == "c"
            else f"Ersilia Model Hub annotation models (n = {len(per_model)})"
        )
        plot_bars(
            ax, per_model, meta, pathogen_color, ylabel, xlabel, legend=panel == "c"
        )
        for model, (label, text_xy, *from_zero) in HIGHLIGHTS[panel].items():
            highlight_bar(ax, per_model, model, label, text_xy, *from_zero)
        panel_letter(ax, panel, x=-0.06, y=1.06)

    stylia.save_figure(os.path.join(png_dir, f"{NAME}.png"))
    stylia.save_figure(os.path.join(pdf_dir, f"{NAME}.pdf"))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument(
        "--refresh", action="store_true", help="recompute the summary CSVs"
    )
    args = parser.parse_args()

    # Format: print | Style: article. All text in Arial, including math text (the 10^n legend labels).
    stylia.set_format("print")
    stylia.set_style("article")
    matplotlib.rcParams.update(
        {
            "mathtext.fontset": "custom",
            "mathtext.rm": "Arial",
            "mathtext.it": "Arial:italic",
            "mathtext.bf": "Arial:bold",
            "mathtext.default": "regular",
        }
    )

    meta = load_airtable_metadata(verbose=False).set_index("Identifier")
    if args.refresh or not (os.path.exists(bins_path) and os.path.exists(hist_path)):
        print("Computing the property summaries (a, b) from step 18's cache...")
        compute_property_summaries(meta)
    if args.refresh or not os.path.exists(corr_path):
        print("Computing the model correlations (c, d) from step 19's pairs...")
        compute_model_correlations(meta)
    make_figure(meta)
    print(f"Saved {os.path.join(pdf_dir, NAME + '.pdf')} and the PNG")


if __name__ == "__main__":
    main()
