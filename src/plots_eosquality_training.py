"""Step 16 figure — how close the reference library is to each model's training data (eosquality).

Reads ONLY ``16_summary.csv`` and ``16_groups.csv`` written by ``scripts/16_eosquality_training.py``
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
import stylia as st
from matplotlib.lines import Line2D
from matplotlib.patches import PathPatch
from matplotlib.path import Path

from plotting_base import MultiPanelPlot
from plotting_colors import REFERENCE_LINE, distinct_colors, hue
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
INNER_OUTER_BOX = 0.3  # box height of both boxes in the inner-vs-outer panel (row = 1)
LEFT_MARGIN = 0.26  # room for the row labels (figure fraction)
COLUMN_GAP = 0.3  # gap between score columns (fraction of column width)


def _row_order(groups, pathogens):
    """Rows top to bottom: pathogens in config order (then model id), then cytotox, then abx."""
    pos = {c: i for i, c in enumerate(pathogens["code"])}
    names = dict(zip(pathogens["code"], pathogens["pathogen"]))

    def key(r):
        code = r["group"].split("_")[0]
        return (
            0 if r["kind"] == "bioactivity" else 1 if r["kind"] == "cytotox" else 2,
            pos.get(code, 99),
            r["model"],
        )

    g = groups.copy()
    g["_k"] = g.apply(key, axis=1)
    g = g.sort_values("_k")
    labels = []
    for _, r in g.iterrows():
        if r["kind"] == "bioactivity":
            labels.append(f"{abbrev(names[r['group'].split('_')[0]])} – {r['model']}")
        else:
            labels.append(f"{KIND_LABELS[r['kind']]} – {r['model']}")
    return g.reset_index(drop=True), labels


class EosqualityTrainingPlot(MultiPanelPlot):
    """Five score columns x one row per endpoint group."""

    def __init__(self, summary, groups, pathogens, cells=(9, 6)):
        axs = self._new_figure(1, len(COLUMNS), cells, "16_eosquality_training")
        # stylia's default leaves wide gutters between narrow axes; give the data the width instead.
        self.fig.set_layout_engine("none")
        self.fig.subplots_adjust(left=LEFT_MARGIN, right=0.98, wspace=COLUMN_GAP)
        if summary.empty or groups.empty:
            self._unavailable()
            return
        order, labels = _row_order(groups, pathogens)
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


LEADER_WIDTH = 0.4
LEADER_TOP, LEADER_BOTTOM = 0.985, 0.03  # label column extent (figure fraction)


def _leader_labels(fig, ax, texts, x_text):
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
    ys = np.linspace(LEADER_TOP, LEADER_BOTTOM, len(texts))
    for i, (text, y_lab) in enumerate(zip(texts, ys)):
        y_row = to_fig.transform(ax.transData.transform((0, i)))[1]
        fig.text(
            x_text,
            y_lab,
            text,
            ha="right",
            va="center",
            fontsize=st.FONTSIZE_SMALL,
        )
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
    ):
        if style == "dumbbell":
            name = "16_eosquality_dumbbell" + ("" if density is None else "_violin")
        else:
            name = "16_eosquality_inner_outer" + ("" if labels else "_nolabels")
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
        # Only the pathogen activity endpoints are shown here; the cytotoxicity and antibiotic-
        # resemblance rows are left out (they stay in the summary CSVs and the main panel).
        order, row_labels = _row_order(
            groups[groups["kind"] == "bioactivity"], pathogens
        )
        o = outer[outer["score"] == "trn_tanimoto_raw"].set_index("group")
        i_ = inner.set_index("group")
        # Rows sorted by the inner (grey) median, lowest first; groups without inner stats last.
        order["_label"] = row_labels
        order["_inner"] = order["group"].map(i_["median"])
        order = order.sort_values(
            "_inner", ascending=True, na_position="last"
        ).reset_index(drop=True)
        labels_text = order["_label"].tolist()
        # One colour per pathogen, in the config order (palette positions, not tied to other steps).
        codes = pathogens["code"].tolist()
        pathogen_colors = dict(zip(codes, distinct_colors(len(codes))))
        for yi, r in order.iterrows():
            g = r["group"]
            if style == "dumbbell":
                if g not in i_.index or g not in o.index:
                    continue
                si, so = i_.loc[g], o.loc[g]
                col_out = pathogen_colors.get(g.split("_")[0], KIND_COLORS[r["kind"]])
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
                            ax.fill_between(
                                d["x"],
                                yi - half,
                                yi + half,
                                color=c,
                                alpha=0.35,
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
                for st_, c, area in (
                    (si, REFERENCE_LINE, _dot_area(si["n"])),
                    (so, col_out, DUMBBELL_DOT),
                ):
                    ax.scatter(
                        st_["median"],
                        yi,
                        s=area,
                        color=c,
                        edgecolors="white",
                        linewidths=0.4,
                        zorder=3,
                    )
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
        if style == "dumbbell":
            # Pathogen is the colour; the model id goes in a column on the left, spread over the
            # full figure height with a leader line to each row's tick.
            ax.set_yticklabels([])
            _leader_labels(
                self.fig, ax, [t.split(" – ")[-1] for t in labels_text], x_text=0.115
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
        if style != "dumbbell":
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
                c for c in codes if (order["group"].str.split("_").str[0] == c).any()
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
            small = {"fontsize": st.FONTSIZE_SMALL, "title_fontsize": st.FONTSIZE_SMALL}
            colour_legend = ax.legend(
                handles=colour_key,
                title="Reference library (colour = pathogen)",
                loc="lower left",
                bbox_to_anchor=(-0.02, 1.0),
                ncol=3,
                frameon=False,
                handletextpad=0.1,
                columnspacing=0.4,
                labelspacing=0.2,
                borderaxespad=0.2,
                **small,
            )
            ax.add_artist(colour_legend)
            ax.legend(
                handles=size_key,
                title="Training set, molecules",
                loc="lower right",
                bbox_to_anchor=(1.0, 1.0),
                ncol=1,
                frameon=False,
                handletextpad=0.1,
                labelspacing=0.2,
                borderaxespad=0.2,
                **small,
            )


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
    )
    footprints = {}
    if plot.is_available:
        _save_keeping_layout(plot, output_dir)
        footprints[plot.name] = list(plot.cells)
        print(f"  figure: {plot.name}  ({plot.cells[0]} x {plot.cells[1]} cells)")
    else:
        print("  [skip figure] no inner/outer summary rows to plot")
    merge_figure_cells(output_dir, footprints)
    return plot
