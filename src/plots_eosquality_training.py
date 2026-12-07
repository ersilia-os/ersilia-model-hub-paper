"""Step 17 figure — how close the reference library is to each model's training data (eosquality).

Reads ONLY ``17_summary.csv`` and ``17_groups.csv`` written by ``scripts/17_eosquality_training.py``
(per group x score: median, q25, q75, min, max, mean), per the repo's "feed figures from summary
CSVs" rule — never the per-molecule score files.

One panel, five columns sharing one row axis (one row per endpoint group, grouped by pathogen, then
the cytotoxicity and antibiotic-resemblance models):

* ``trn_tanimoto_raw``  mean Tanimoto similarity to the 5 nearest training molecules (box = IQR,
  whiskers = min-max of the scored sample).
* ``trn_tanimoto_pct``  the same Tanimoto distance as a percentile of the training set's own
  leave-one-out distances (it saturates near 0 when the library is far from the training data).
* ``trn_physchem_pct``  physicochemical-descriptor similarity as a percentile of the training set's own
  leave-one-out distances; the dashed line at 0.5 is "as ordinary as a typical training molecule".
* ``trn_match``         fraction of the sample whose structure (InChIKey connectivity layer) IS a
  training molecule.
* ``trn_scaffold``      the same for the Murcko scaffold.

No cutoff is drawn or applied: the figure shows the distributions as eosquality reports them.
"""

import os

import numpy as np
import pandas as pd
import stylia as st
from matplotlib.lines import Line2D
from matplotlib.patches import PathPatch
from matplotlib.path import Path

from plotting_base import MultiPanelPlot
from plotting_colors import (
    REFERENCE_LINE,
    distinct_colors,
    hue,
    pathogen_activity_colors,
)
from plotting_utils import (
    abbrev,
    box_from_stats,
    merge_figure_cells,
    ref_line,
    swatch_legend,
)

#: Column order: (summary score, axis label, kind of mark).
COLUMNS = [
    ("trn_tanimoto_raw", "Tanimoto to 5-NN", "box"),
    ("trn_tanimoto_pct", "Tanimoto percentile", "box"),
    ("trn_physchem_pct", "Physchem percentile", "box"),
    ("trn_match", "Structure in training", "bar"),
    ("trn_scaffold", "Scaffold in training", "bar"),
]

#: Row colour by group kind.
KIND_COLORS = {
    "bioactivity": hue("periwinkle"),
    "cytotox": hue("crimson"),
    "abx": hue("cobalt"),
}
KIND_LABELS = {
    "bioactivity": "Activity",
    "cytotox": "Cytotoxicity",
    "abx": "Antibiotic resemblance",
}

BOX_WIDTH = 0.6
DUMBBELL_BAND = 0.5  # IQR band height of the dumbbell panel (row = 1)
VIOLIN_HEIGHT = (
    0.9  # violin height of the dumbbell panel (row = 1); neighbours almost touch
)
DUMBBELL_DOT = 9  # median dot area (points^2)
VIOLIN_ALPHA_INNER = 0.2  # grey (training vs itself) violin opacity: light, it sits behind the coloured one
VIOLIN_ALPHA_OUTER = 0.5  # coloured (library vs training) violin opacity
INNER_OUTER_BOX = 0.3  # box height of both boxes in the inner-vs-outer panel (row = 1)
SHOW_MODEL_LABELS = False  # write config/eosquality_model_labels.csv descriptions beside model ids
KEY_TITLE_GAP = 2  # points between a legend title and its entries
KEY_GAP = 0.01  # axes fraction between the two stacked legends
LEFT_MARGIN = 0.26  # room for the row labels (figure fraction)
COLUMN_GAP = 0.3  # gap between score columns (fraction of column width)


def _row_order(groups, pathogens):
    """Rows top to bottom: pathogens in config order (then model id), then cytotox, then abx."""
    pos = {c: i for i, c in enumerate(pathogens["code"])}
    names = dict(zip(pathogens["code"], pathogens["pathogen"]))

    def key(r):
        code = r["group"].split("_")[0]
        return (
            0 if r["kind"] in ("bioactivity", "pooled") else 1 if r["kind"] == "cytotox" else 2,
            pos.get(code, 99),
            r["model"],
        )

    g = groups.copy()
    g["_k"] = g.apply(key, axis=1)
    g = g.sort_values("_k")
    labels = []
    for _, r in g.iterrows():
        if r["kind"] == "pooled":
            labels.append(f"Several pathogens – {r['model']}")
        elif r["kind"] == "bioactivity":
            labels.append(f"{abbrev(names[r['group'].split('_')[0]])} – {r['model']}")
        else:
            labels.append(f"{KIND_LABELS[r['kind']]} – {r['model']}")
    return g.reset_index(drop=True), labels


class EosqualityTrainingPlot(MultiPanelPlot):
    """Five score columns x one row per endpoint group."""

    def __init__(self, summary, groups, pathogens, cells=(9, 6)):
        axs = self._new_figure(1, len(COLUMNS), cells, "17_eosquality_training")
        # stylia's default leaves wide gutters between narrow axes; give the data the width instead.
        self.fig.set_layout_engine("none")
        self.fig.subplots_adjust(left=LEFT_MARGIN, right=0.98, wspace=COLUMN_GAP)
        if summary.empty or groups.empty:
            self._unavailable()
            return
        order, labels = _row_order(_without_pooled(groups), pathogens)
        for i, (score, xlabel, mark) in enumerate(COLUMNS):
            ax = axs.next()
            sub = summary[summary["score"] == score].set_index("group")
            for yi, r in order.iterrows():
                if r["group"] not in sub.index:
                    continue
                s = sub.loc[r["group"]]
                color = KIND_COLORS[r["kind"]]
                if mark == "box":
                    box_from_stats(
                        ax,
                        {
                            "median": s["median"],
                            "q1": s["q25"],
                            "q3": s["q75"],
                            "whisker_lo": s["min"],
                            "whisker_hi": s["max"],
                        },
                        yi,
                        color,
                        vert=False,
                        width=BOX_WIDTH,
                    )
                else:
                    ax.barh(yi, s["mean"], height=BOX_WIDTH, color=color, linewidth=0)
            if score == "trn_physchem_pct":
                ref_line(ax, 0.5, axis="x")
            ax.set_ylim(len(order) - 0.5, -0.5)
            if mark == "box":
                ax.set_xlim(0, 1)
                ax.set_xticks([0, 0.5, 1])
            else:
                top = float(summary.loc[summary["score"] == score, "mean"].max())
                ax.set_xlim(0, max(top * 1.1, 1e-3))
            if i == 0:
                ax.set_yticks(range(len(order)))
                ax.set_yticklabels(labels)
            else:
                ax.set_yticks(range(len(order)))
                ax.set_yticklabels([])
            st.label(ax, xlabel=xlabel, ylabel="")
        present = [k for k in KIND_COLORS if (order["kind"] == k).any()]
        swatch_legend(
            ax,
            {KIND_LABELS[k]: KIND_COLORS[k] for k in present},
            loc="lower right",
            bbox_to_anchor=(1.0, 1.0),
            ncol=len(present),
        )


def _save_keeping_layout(plot, output_dir):
    """Save PNG + PDF like ``BasePlot.save`` but WITHOUT stylia's ``tight_layout`` (it would undo
    the column spacing set in ``EosqualityTrainingPlot``)."""
    import matplotlib.pyplot as plt

    for sub, ext in (("png", ".png"), ("pdf", ".pdf")):
        folder = os.path.join(output_dir, sub)
        os.makedirs(folder, exist_ok=True)
        plot.fig.savefig(
            os.path.join(folder, plot.name + ext),
            dpi=600,
            transparent=False,
            bbox_inches="tight",
        )
    plt.close(plot.fig)


def save_eosquality_training_figure(summary, groups, pathogens, output_dir):
    """Build, save (PNG + PDF) and record the footprint of the panel."""
    plot = EosqualityTrainingPlot(summary, groups, pathogens)
    footprints = {}
    if plot.is_available:
        _save_keeping_layout(plot, output_dir)
        footprints[plot.name] = list(plot.cells)
        print(
            f"  figure: {plot.name}  ({plot.cells[0]} x {plot.cells[1]} cells)"
            f" -> {os.path.join(output_dir, 'pdf')}"
        )
    else:
        print("  [skip figure] no eosquality training summary rows to plot")
    merge_figure_cells(output_dir, footprints)
    return plot


#: Training-set sizes (molecules) the grey dot's area is scaled between, and the dot areas.
N_TRAIN_RANGE = (100, 100_000)
INNER_DOT_AREAS = (2.5, 20)


def _dot_area(n):
    """Dot area for a training set of ``n`` molecules: linear in log10(n), clipped to the range."""
    lo, hi = (np.log10(v) for v in N_TRAIN_RANGE)
    f = float(np.clip((np.log10(max(n, 1)) - lo) / (hi - lo), 0, 1))
    return INNER_DOT_AREAS[0] + f * (INNER_DOT_AREAS[1] - INNER_DOT_AREAS[0])


def _step03_pathogen_colors(output_dir):
    """The step-03 ``pathogen_activity_ratios`` hue per pathogen code, or ``None`` if step 03 has not run.

    One pathogen must read as ONE colour across the manuscript, so this reuses the palette steps 03 and 05
    use: :func:`plotting_colors.pathogen_activity_colors` over the dataset counts in step 03's small
    ``dataset_sizes.csv`` (a sibling-output dependency, as in ``plots_euopenscreen``).
    """
    path = os.path.join(
        output_dir, "..", "03_chembl_models_performance", "dataset_sizes.csv"
    )
    if not os.path.exists(path):
        return None
    d = pd.read_csv(path)
    if d.empty or "pathogen" not in d.columns:
        return None
    return pathogen_activity_colors(d.groupby("pathogen").size().to_dict())


def _without_pooled(groups):
    """The per-pathogen groups only: pooled rows exist for the dumbbell panel alone."""
    return groups[groups["kind"] != "pooled"]


def _dumbbell_groups(groups):
    """Dumbbell rows: pathogen activity groups, with a pooled row replacing its model's per-pathogen rows."""
    pooled_models = set(groups.loc[groups["kind"] == "pooled", "model"])
    keep = (
        (groups["kind"] == "bioactivity") & ~groups["model"].isin(pooled_models)
    ) | (groups["kind"] == "pooled")
    return groups[keep]


def _row_pathogens(row, codes):
    """Pathogen codes of a row, in config order (a pooled row has several)."""
    raw = row["pathogens"] if "pathogens" in row.index else None
    own = (
        [p for p in str(raw).split(";") if p and p != "nan"]
        if isinstance(raw, str)
        else [row["group"].split("_")[0]]
    )
    return [c for c in codes if c in own]


def _stripes(ax, x, yi, half, colors, alpha):
    """Fill a violin (half-height ``half`` at each x) as horizontal stripes, one colour each."""
    n = len(colors)
    for k, c in enumerate(colors):
        lo = yi - half + 2 * half * k / n
        hi = yi - half + 2 * half * (k + 1) / n
        ax.fill_between(x, lo, hi, color=c, alpha=alpha, linewidth=0, zorder=1)


def _pie_dot(ax, x, y, colors, area):
    """A dot split into equal wedges, one colour each (a plain dot for a single colour)."""
    n = len(colors)
    if n == 1:
        ax.scatter(x, y, s=area, color=colors[0], edgecolors="white", linewidths=0.4, zorder=3)
        return
    for k, c in enumerate(colors):
        t = np.linspace(2 * np.pi * k / n, 2 * np.pi * (k + 1) / n, 16)
        verts = [(0.0, 0.0), *zip(np.cos(t), np.sin(t)), (0.0, 0.0)]
        ax.scatter(x, y, s=area, marker=verts, color=c, edgecolors="none", zorder=3)
    ax.scatter(x, y, s=area, marker="o", facecolors="none", edgecolors="white", linewidths=0.4, zorder=3.1)


LEADER_WIDTH = 0.4
LEADER_TOP, LEADER_BOTTOM = 0.985, 0.03  # label column extent (figure fraction)

#: Violin dumbbell layout (2026-12-07, user-directed): the plot frame is fixed at this size (mm);
#: x ticks and label on top; reference-library key below the frame, centred on it, 3 columns;
#: training-set size key on the right. The page is cropped round the content, the frame unchanged.
VIOLIN_FRAME_MM = (53.808, 45.268)
#: Room left of the frame for the model-label column and its leaders, and below it for the key, mm
#: (only where the frame sits on the working canvas; the saved page is cropped to the content).
VIOLIN_LEFT_MM, VIOLIN_BOTTOM_MM = 30.0, 35.0
#: Gap between the model labels' right edge and the frame, mm (the leaders run across it).
VIOLIN_LEADER_RUN_MM = 7.0
#: Gap between the frame and each key, mm.
VIOLIN_KEY_GAP_MM = 1.5
#: How far the model-label column runs below the bottom of the reference-library key, mm.
VIOLIN_LABEL_OVERFLOW_MM = 5.0
#: Mathtext (the 10^n of the size key) in Arial, as every other text.
MATHTEXT_ARIAL = {"mathtext.fontset": "custom", "mathtext.rm": "Arial", "mathtext.default": "regular"}


def _model_labels():
    """Short source description per model id, from ``config/eosquality_model_labels.csv`` (empty if absent)."""
    path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "config", "eosquality_model_labels.csv")
    if not SHOW_MODEL_LABELS or not os.path.exists(path):
        return {}
    d = pd.read_csv(path)
    # ChEMBL / ChEMBL-PubChem is the default source for most rows, so it is left unwritten: only
    # rows with a distinct source (EU-OPENSCREEN, CO-ADD, published models) carry a description.
    d = d[~d["label"].str.startswith("ChEMBL")]
    return dict(zip(d["model_id"], d["label"]))


def _model_label(model, labels):
    """``eosXXXX description`` when a description is known, else the bare id."""
    return f"{model} {labels[model]}" if labels and model in labels else model


def _leader_labels(fig, ax, texts, x_text, top=None, bottom=None):
    """Row labels in a column spread over the full figure height, joined to their ticks.

    Rows are too close together to carry text, so the labels are spaced evenly from
    ``LEADER_TOP`` to ``LEADER_BOTTOM`` (figure fractions, right-aligned at ``x_text``) and each has a
    thin line to the left end of its row, which slopes wherever the two heights differ.
    """
    to_fig = fig.transFigure.inverted()
    # The curves continue the y ticks: both are drawn thin and grey, ending where a tick ends.
    ax.tick_params(axis="y", color=REFERENCE_LINE, width=LEADER_WIDTH)
    tick = ax.yaxis.get_major_ticks()[0].tick1line
    tick_len = tick.get_markersize() / 72 / fig.get_figwidth()
    x_row = ax.get_position().x0 - tick_len
    ys = np.linspace(LEADER_TOP if top is None else top,
                     LEADER_BOTTOM if bottom is None else bottom, len(texts))
    artists = []
    for i, (text, y_lab) in enumerate(zip(texts, ys)):
        y_row = to_fig.transform(ax.transData.transform((0, i)))[1]
        t = fig.text(
            x_text,
            y_lab,
            text,
            ha="right",
            va="center",
            fontsize=st.FONTSIZE_SMALL,
        )
        artists.append(t)
        # S-shaped Bezier: leaves the label and reaches the tick horizontally.
        x0, x1 = x_text + 0.008, x_row
        xm = (x0 + x1) / 2
        fig.add_artist(
            PathPatch(
                Path(
                    [(x0, y_lab), (xm, y_lab), (xm, y_row), (x1, y_row)],
                    [Path.MOVETO, Path.CURVE4, Path.CURVE4, Path.CURVE4],
                ),
                transform=fig.transFigure,
                facecolor="none",
                edgecolor=REFERENCE_LINE,
                linewidth=LEADER_WIDTH,
                capstyle="butt",
            )
        )
    return artists


class InnerOuterPlot(MultiPanelPlot):
    """Tanimoto similarity within the training set (inner) vs reference library to it (outer).

    Two boxes per endpoint group: the grey box is the training molecules' own leave-one-out mean
    Tanimoto to their 5 nearest other training molecules ("inner"); the coloured box is the same
    quantity for the reference-library sample against the training set ("outer", the
    ``trn_tanimoto_raw`` column of the main panel). Rows are sorted by the inner median (lowest first). Boxes show the IQR and median only (no whiskers).
    """

    def __init__(
        self,
        outer,
        inner,
        groups,
        pathogens,
        cells=(3.5, 3),
        labels=True,
        style="box",
        density=None,
        pathogen_colors=None,
        model_labels=None,
    ):
        if style == "dumbbell":
            name = "17_eosquality_dumbbell" + ("" if density is None else "_violin")
        else:
            name = "17_eosquality_inner_outer" + ("" if labels else "_nolabels")
        axs = self._new_figure(1, 1, cells, name)
        if outer.empty or inner.empty or groups.empty:
            self._unavailable()
            return
        self.fig.set_layout_engine("none")
        if style == "dumbbell":
            # Pathogen is a colour (legend above), so only the model id is written, on the right.
            self.fig.subplots_adjust(left=0.2, right=0.97, top=0.93, bottom=0.1)
        elif labels:
            self.fig.subplots_adjust(left=0.4, right=0.82, top=0.93, bottom=0.08)
        else:
            self.fig.subplots_adjust(left=0.12, right=0.97, top=0.93, bottom=0.12)
        ax = axs.next()
        violin = style == "dumbbell" and density is not None
        if violin:
            # Fixed frame on a roomy canvas; the saved page is cropped round the content.
            mm = 1 / 25.4
            fw, fh = VIOLIN_FRAME_MM
            canvas_w, canvas_h = VIOLIN_LEFT_MM + fw + 40.0, VIOLIN_BOTTOM_MM + fh + 20.0
            self.fig.set_size_inches(canvas_w * mm, canvas_h * mm)
            # Placed against the size the canvas actually took (it snaps to whole pixels).
            canvas_w, canvas_h = (v * 25.4 for v in self.fig.get_size_inches())
            ax.set_position([VIOLIN_LEFT_MM / canvas_w, VIOLIN_BOTTOM_MM / canvas_h,
                             fw / canvas_w, fh / canvas_h])
        # Only the pathogen activity endpoints are shown here; the cytotoxicity and antibiotic-
        # resemblance rows are left out (they stay in the summary CSVs and the main panel).
        if style == "dumbbell":
            sel = _dumbbell_groups(groups)  # a pooled row replaces its model's per-pathogen rows
        else:
            sel = groups[groups["kind"] == "bioactivity"]
        order, row_labels = _row_order(sel, pathogens)
        o = outer[outer["score"] == "trn_tanimoto_raw"].set_index("group")
        i_ = inner.set_index("group")
        # Rows sorted by the inner (grey) median, lowest first; groups without inner stats last.
        order["_label"] = row_labels
        order["_inner"] = order["group"].map(i_["median"])
        order = order.sort_values(
            "_inner", ascending=True, na_position="last"
        ).reset_index(drop=True)
        labels_text = order["_label"].tolist()
        # One colour per pathogen: the palette of steps 03 and 05 (see _step03_pathogen_colors). Only if
        # step 03 has not run, fall back to positions in the config order.
        codes = pathogens["code"].tolist()
        if not pathogen_colors or not set(codes) <= set(pathogen_colors):
            pathogen_colors = dict(zip(codes, distinct_colors(len(codes))))
        for yi, r in order.iterrows():
            g = r["group"]
            if style == "dumbbell":
                if g not in i_.index or g not in o.index:
                    continue
                si, so = i_.loc[g], o.loc[g]
                row_codes = _row_pathogens(r, codes)
                row_cols = [pathogen_colors[c] for c in row_codes] or [KIND_COLORS["bioactivity"]]
                col_out = row_cols[0]
                # Distribution (translucent), then the connector between the medians, then the dots.
                for src, st_, c in (
                    ("inner", si, REFERENCE_LINE),
                    ("outer", so, col_out),
                ):
                    if density is not None:
                        d = density[
                            (density["group"] == g) & (density["source"] == src)
                        ]
                        if not d.empty:
                            half = d["density"].to_numpy() * VIOLIN_HEIGHT / 2
                            if src == "outer" and len(row_cols) > 1:
                                _stripes(ax, d["x"], yi, half, row_cols, VIOLIN_ALPHA_OUTER)
                            else:
                                ax.fill_between(
                                    d["x"],
                                    yi - half,
                                    yi + half,
                                    color=c,
                                    alpha=(
                                        VIOLIN_ALPHA_OUTER
                                        if src == "outer"
                                        else VIOLIN_ALPHA_INNER
                                    ),
                                    linewidth=0,
                                    zorder=1,
                                )
                        continue
                    ax.barh(
                        yi,
                        st_["q75"] - st_["q25"],
                        left=st_["q25"],
                        height=DUMBBELL_BAND,
                        color=c,
                        alpha=0.35,
                        linewidth=0,
                        zorder=1,
                    )
                ax.plot(
                    [so["median"], si["median"]],
                    [yi, yi],
                    color=REFERENCE_LINE,
                    linewidth=0.8,
                    zorder=2,
                )
                _pie_dot(ax, si["median"], yi, [REFERENCE_LINE], _dot_area(si["n"]))
                _pie_dot(ax, so["median"], yi, row_cols, DUMBBELL_DOT)
                continue
            # Same row position and same box height; the outer box is drawn last, on top.
            for sub, width, color in (
                (i_, INNER_OUTER_BOX, REFERENCE_LINE),
                (o, INNER_OUTER_BOX, KIND_COLORS[r["kind"]]),
            ):
                if g not in sub.index:
                    continue
                s = sub.loc[g]
                box_from_stats(
                    ax,
                    {
                        "median": s["median"],
                        "q1": s["q25"],
                        "q3": s["q75"],
                        "whisker_lo": s["q25"],
                        "whisker_hi": s["q75"],
                    },
                    yi,
                    color,
                    vert=False,
                    width=width,
                )
        ax.set_ylim(len(order) - 0.5, -0.5)
        ax.set_xlim(0, 1)
        ax.set_xticks([0, 0.5, 1])
        ax.set_yticks(range(len(order)))
        if violin:
            ax.set_yticklabels([])  # model labels are added once the keys are placed (below)
        elif style == "dumbbell":
            # Pathogen is the colour; the model id goes in a column on the left, spread over the
            # full figure height with a leader line to each row's tick.
            ax.set_yticklabels([])
            self.label_artists = _leader_labels(
                self.fig,
                ax,
                [_model_label(t.split(" – ")[-1], model_labels) for t in labels_text],
                x_text=0.115,
            )
        elif labels:
            # Description on the left, model id on the right (second y axis sharing the rows).
            ax.set_yticklabels([label.split(" – ")[0] for label in labels_text])
            ax_r = ax.twinx()
            ax_r.set_ylim(ax.get_ylim())
            ax_r.grid(False)  # the left axis already draws the row guides
            ax_r.set_yticks(range(len(order)))
            ax_r.set_yticklabels([label.split(" – ")[-1] for label in labels_text])
        else:
            # Row labels are dropped: rows only need the height of their boxes.
            ax.set_yticklabels([])
        st.label(ax, xlabel="Tanimoto to 5-NN in training", ylabel="")
        if violin:
            ax.xaxis.tick_top()  # x ticks, tick labels and axis label on top (2026-12-07)
            ax.xaxis.set_label_position("top")
            self._violin_keys(ax, order, codes, pathogens, pathogen_colors, labels_text,
                              model_labels)
        elif style != "dumbbell":
            swatch_legend(
                ax,
                {
                    "Training set (inner)": REFERENCE_LINE,
                    "Reference library (outer)": KIND_COLORS["bioactivity"],
                },
                loc="lower right",
                bbox_to_anchor=(1.0, 1.0),
                ncol=2,
            )
        else:
            names = dict(zip(pathogens["code"], pathogens["pathogen"]))
            present = [
                c
                for c in codes
                if any(c in _row_pathogens(r, codes) for _, r in order.iterrows())
            ]
            dot = {"marker": "o", "linestyle": "", "markeredgecolor": "white"}
            colour_key = [
                Line2D(
                    [],
                    [],
                    color=pathogen_colors[c],
                    markersize=5,
                    label=abbrev(names[c]),
                    **dot,
                )
                for c in present
            ]
            size_key = [
                Line2D(
                    [],
                    [],
                    color=REFERENCE_LINE,
                    markersize=float(np.sqrt(_dot_area(n))),
                    label=f"{n:,}",
                    **dot,
                )
                for n in (100, 1_000, 10_000, 100_000)
            ]
            # Keys start at the figure's left edge (the label column is empty up there), since the
            # axes are too narrow to hold them once the row labels carry descriptions.
            self.fig.canvas.draw()
            inv = ax.transAxes.inverted()
            boxes = [inv.transform(t.get_window_extent().get_points()) for t in self.label_artists]
            key_x = min(b[0, 0] for b in boxes)
            key_c = (key_x + 1.0) / 2  # centre of the saved figure: leftmost label to axes right edge
            key_y = max(1.0, max(b[1, 1] for b in boxes))  # clear the top label too
            colour_legend = ax.legend(
                handles=colour_key,
                title="Reference library",
                loc="lower center",
                bbox_to_anchor=(key_c, key_y),
                ncol=3,
                frameon=False,
                handletextpad=0.1,
                columnspacing=0.4,
                labelspacing=0.2,
                borderaxespad=0.2,
            )
            ax.add_artist(colour_legend)
            # Stacked above the colour key (side by side they collide on narrow panels): the
            # offset is the colour key's own height, measured after a draw.
            colour_legend._legend_box.sep = KEY_TITLE_GAP  # gap between title and entries
            self.fig.canvas.draw()
            key_box = colour_legend.get_window_extent().transformed(ax.transAxes.inverted())
            key_h = key_box.height
            size_legend = ax.legend(
                handles=size_key,
                title="Training set molecules",
                loc="lower center",
                bbox_to_anchor=(key_c, key_y + key_h + KEY_GAP),
                ncol=4,
                columnspacing=0.4,
                frameon=False,
                handletextpad=0.1,
                labelspacing=0.2,
                borderaxespad=0.2,
            )
            size_legend._legend_box.sep = KEY_TITLE_GAP


def _violin_keys_impl(self, ax, order, codes, pathogens, pathogen_colors, labels_text,
                      model_labels):
    """Keys and model labels of the violin dumbbell (see :data:`VIOLIN_FRAME_MM`).

    Reference library (pathogen colour) below the frame, centred on it, 3 columns; training-set size
    on the right, centred on the frame's height, titled on two lines, sizes as powers of ten; then
    the model-label column, spread from the top of the top tick labels to the bottom of the colour
    key, with a leader to each row.
    """
    import matplotlib

    fig = self.fig
    mm = 1 / 25.4
    fig_w, fig_h = fig.get_size_inches()
    names = dict(zip(pathogens["code"], pathogens["pathogen"]))
    present = [c for c in codes if any(c in _row_pathogens(r, codes) for _, r in order.iterrows())]
    dot = {"marker": "o", "linestyle": "", "markeredgecolor": "white"}
    colour_key = [Line2D([], [], color=pathogen_colors[c], markersize=5, label=abbrev(names[c]),
                         **dot) for c in present]
    with matplotlib.rc_context(MATHTEXT_ARIAL):
        size_key = [Line2D([], [], color=REFERENCE_LINE, markersize=float(np.sqrt(_dot_area(n))),
                           label=f"$10^{{{int(np.log10(n))}}}$", **dot)
                    for n in (100, 1_000, 10_000, 100_000)]
        gap_x = VIOLIN_KEY_GAP_MM * mm / (ax.get_position().width * fig_w)
        gap_y = VIOLIN_KEY_GAP_MM * mm / (ax.get_position().height * fig_h)
        colour_legend = ax.legend(
            handles=colour_key, title="Reference library", loc="upper center",
            bbox_to_anchor=(0.5, -gap_y), ncol=3, frameon=False, handletextpad=0.1,
            columnspacing=0.4, labelspacing=0.2, borderaxespad=0.0)
        colour_legend._legend_box.sep = KEY_TITLE_GAP
        ax.add_artist(colour_legend)
        size_legend = ax.legend(
            handles=size_key, title="Training set\nmolecules", loc="center left",
            bbox_to_anchor=(1.0 + gap_x, 0.5), ncol=1, frameon=False, handletextpad=0.3,
            labelspacing=0.4, borderaxespad=0.0)
        size_legend._legend_box.sep = KEY_TITLE_GAP
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    to_fig = fig.transFigure.inverted()
    tops = [t.get_window_extent(renderer).y1 for t in ax.get_xticklabels() if t.get_text()]
    tops.append(ax.xaxis.label.get_window_extent(renderer).y1)
    top = to_fig.transform((0, max(tops)))[1]
    bottom = to_fig.transform((0, colour_legend.get_window_extent(renderer).y0))[1]
    frame_x0 = ax.get_position().x0 * fig_w
    x_text = (frame_x0 - VIOLIN_LEADER_RUN_MM * mm) / fig_w
    # Labels are centred on their line: keep the first and last half a line inside the span.
    half = 0.5 * st.FONTSIZE_SMALL / 72 / fig_h
    texts = [_model_label(t.split(" – ")[-1], model_labels) for t in labels_text]
    top, bottom = top - half, bottom + half
    # User-directed (2026-12-07): the first label half a line lower than the top of the tick band,
    # and the column running VIOLIN_LABEL_OVERFLOW_MM further down, past the key.
    step = (top - bottom) / max(len(texts) - 1, 1)
    top -= step / 2
    bottom -= VIOLIN_LABEL_OVERFLOW_MM * mm / fig_h
    self.label_artists = _leader_labels(fig, ax, texts, x_text=x_text, top=top, bottom=bottom)
    # The axis title on the first label's line (2026-12-07, user-directed), centred on the frame.
    title_y = ax.transAxes.inverted().transform(fig.transFigure.transform((0, top)))[1]
    ax.xaxis.set_label_coords(0.5, title_y)
    ax.xaxis.label.set_verticalalignment("center")


InnerOuterPlot._violin_keys = _violin_keys_impl


def save_inner_outer_figure(
    outer,
    inner,
    groups,
    pathogens,
    output_dir,
    labels=True,
    cells=(3.5, 3),
    style="box",
    density=None,
):
    """Build, save (PNG + PDF) and record the footprint of the inner-vs-outer panel."""
    plot = InnerOuterPlot(
        outer,
        inner,
        groups,
        pathogens,
        cells=cells,
        labels=labels,
        style=style,
        density=density,
        pathogen_colors=_step03_pathogen_colors(output_dir),
        model_labels=_model_labels(),
    )
    footprints = {}
    if plot.is_available:
        import matplotlib

        with matplotlib.rc_context(MATHTEXT_ARIAL):
            _save_keeping_layout(plot, output_dir)
        footprints[plot.name] = list(plot.cells)
        print(f"  figure: {plot.name}  ({plot.cells[0]} x {plot.cells[1]} cells)")
    else:
        print("  [skip figure] no inner/outer summary rows to plot")
    merge_figure_cells(output_dir, footprints)
    return plot
