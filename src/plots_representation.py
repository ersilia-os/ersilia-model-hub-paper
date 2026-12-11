"""Plots for steps x06-x07: neighbour overlap between Representation models.

Every panel is drawn from the x07 pair table (one row per model pair) and the family column of
``config/representation_metrics.csv``. Exploratory set, to be refined.
"""

import matplotlib.colors as mcolors
import numpy as np
import pandas as pd
import stylia

from plotting_base import BasePlot
from plotting_colors import (
    REFERENCE_LINE,
    REPRESENTATION_CONSTRUCTION_MARKERS,
    REPRESENTATION_CONSTRUCTION_ORDER,
    REPRESENTATION_FAMILY_COLORS,
    REPRESENTATION_FAMILY_ORDER,
    REPRESENTATION_SIGNAL_COLORS,
    REPRESENTATION_SIGNAL_ORDER,
    hue,
)
from plotting_utils import heatmap, sequential_cmap, swatch_legend


def white_fading_cmap(name: str = "cobalt") -> mcolors.Colormap:
    """stylia's ``FadingColormap`` ramp, but starting at white so a zero reads as blank.

    stylia's preset begins at a pale tint of the hue; here the same top colour is reached from
    white instead.
    """
    top = stylia.FadingColormap(name).cmap(1.0)
    return mcolors.LinearSegmentedColormap.from_list(f"white_{name}", ["white", top])


# Log colour scale of the overlap heatmap: one anchor colour per decade of shared neighbours.
OVERLAP_DECADES = (10, 100, 1_000, 10_000)


def decade_colors() -> list:
    """Colours for 10, 100, 1,000 and 10,000 shared neighbours: periwinkle, turquoise, amber,
    crimson (user choice, 2026-12-10: the scale starts at 10 in purple, ends at 10,000 in red)."""
    return [hue("periwinkle"), hue("turquoise"), hue("amber"), hue("crimson")]


def overlap_log_cmap():
    """``(cmap, norm)`` for a log scale from 10 to 10,000 shared neighbours, one colour per decade;
    values below 10 are clipped to the bottom colour (purple)."""
    colors = decade_colors()
    cmap = mcolors.LinearSegmentedColormap.from_list("overlap_decades", colors)
    cmap.set_under(colors[0])
    return cmap, mcolors.LogNorm(vmin=OVERLAP_DECADES[0], vmax=OVERLAP_DECADES[-1])


def pair_matrix(table: pd.DataFrame, k: int, models: list) -> pd.DataFrame:
    """Symmetric model x model matrix of mean shared fraction at depth k (diagonal 1)."""
    m = pd.DataFrame(np.nan, index=models, columns=models)
    np.fill_diagonal(m.values, 1.0)
    for r in table.itertuples():
        if r.model_a in m.index and r.model_b in m.index:
            v = getattr(r, f"mean_k{k}")
            m.loc[r.model_a, r.model_b] = m.loc[r.model_b, r.model_a] = v
    return m


def family_legend(ax, families, **kw):
    """Swatch legend for the families present, in the fixed family order."""
    vals = set(families.values()) if isinstance(families, dict) else set(families)
    present = [f for f in REPRESENTATION_FAMILY_ORDER if f in vals]
    return swatch_legend(ax, {f: REPRESENTATION_FAMILY_COLORS[f] for f in present}, **kw)


class OverlapHeatmap(BasePlot):
    """Clustered model x model heatmap of the mean number of shared neighbours at one k.

    ``matrix`` holds mean shared fractions (as in the pair table); they are shown as raw counts,
    fraction x k, i.e. how many of each query's top-k neighbours the two models have in common on
    average. Log colour scale (see :func:`overlap_log_cmap`); plain black labels.
    """

    def __init__(self, matrix, k, ax=None, cells=(3, 3), annotate=True):
        BasePlot.__init__(self, ax=ax, cells=cells)
        self.name = f"x07_heatmap_k{k}"
        self.is_available = len(matrix) > 1
        if not self.is_available:
            return
        # Raw counts; the diagonal (k by definition) is blanked so the scale spans the pairs.
        off = matrix * k
        np.fill_diagonal(off.values, np.nan)
        # Log colour scale, 10 to 10,000 with one colour per decade; below 10 is clipped to purple.
        # Square frame filled by the matrix; the colour bar sits in an inset just outside the frame,
        # so it takes no space from the panel and the frame lines up with neighbouring panels.
        cmap, norm = overlap_log_cmap()
        heatmap(self.ax, off, cmap=cmap, norm=norm, annotate=annotate, value_fmt="{:,.0f}",
                text_light_when=lambda v: v < 100, aspect="auto", nan_color="white",
                x_rotation=90)
        self.ax.set_box_aspect(1)
        # Symmetric matrix in the same order on both axes: the row labels name the columns too.
        self.ax.set_xticks([])
        cax = self.ax.inset_axes([1.03, 0.0, 0.04, 1.0])
        cax.set_in_layout(True)  # so tight_layout leaves room for the bar and its label
        cbar = self.fig.colorbar(self.ax.images[0], cax=cax, ticks=OVERLAP_DECADES, format="{x:,.0f}")
        cbar.minorticks_off()
        cbar.set_label(f"Average shared neighbours (of top {k:,})")
        self.label(xlabel="", ylabel="")


class OverlapCurves(BasePlot):
    """Mean shared fraction against neighbour-list depth, one line per model pair.

    Pairs within one family take that family's colour; pairs across families are silver and drawn
    underneath. The dashed line is the random expectation k / (N - 1).
    """

    def __init__(self, table, families, ax=None, cells=(3, 3)):
        BasePlot.__init__(self, ax=ax, cells=cells)
        self.name = "x07_overlap_vs_k"
        levels = sorted(int(c.split("_k")[1]) for c in table.columns if c.startswith("mean_k"))
        self.is_available = len(table) > 0 and len(levels) > 1
        if not self.is_available:
            return
        for within in (False, True):
            for r in table.itertuples():
                fa, fb = families[r.model_a], families[r.model_b]
                if (fa == fb) != within:
                    continue
                y = [getattr(r, f"mean_k{k}") for k in levels]
                color = REPRESENTATION_FAMILY_COLORS[fa] if within else REFERENCE_LINE
                self.ax.plot(levels, y, color=color, alpha=0.8 if within else 0.5, zorder=2 if within else 1)
        chance = [table[f"random_k{k}"].iloc[0] for k in levels]
        self.ax.plot(levels, chance, color="black", linestyle="--", zorder=3)
        self.ax.set_xscale("log")
        self.ax.set_yscale("log")
        family_legend(self.ax, families, loc="lower right")
        self.label(xlabel="Neighbour-list depth (k)", ylabel="Shared neighbours (mean fraction)")


class FamilyMatrix(BasePlot):
    """Family x family mean of the pair means at one k (diagonal: pairs within the family)."""

    def __init__(self, table, families, k, ax=None, cells=(2, 2)):
        BasePlot.__init__(self, ax=ax, cells=cells)
        self.name = f"x07_family_k{k}"
        fams = [f for f in REPRESENTATION_FAMILY_ORDER if f in set(families.values)]
        m = pd.DataFrame(np.nan, index=fams, columns=fams)
        n = pd.DataFrame(0, index=fams, columns=fams)
        vals = {}
        for r in table.itertuples():
            key = tuple(sorted((families[r.model_a], families[r.model_b]),
                               key=REPRESENTATION_FAMILY_ORDER.index))
            vals.setdefault(key, []).append(getattr(r, f"mean_k{k}"))
        for (a, b), v in vals.items():
            m.loc[a, b] = m.loc[b, a] = float(np.mean(v))
            n.loc[a, b] = n.loc[b, a] = len(v)
        self.is_available = m.notna().any().any()
        if not self.is_available:
            return
        top = float(np.nanmax(m.values))
        heatmap(self.ax, m, cmap=sequential_cmap("cobalt"), norm=mcolors.Normalize(0, top),
                annotate=True, value_fmt="{:.3f}", text_light_when=lambda v: v > 0.6 * top,
                aspect="equal")
        for tick in self.ax.get_xticklabels() + self.ax.get_yticklabels():
            tick.set_color(REPRESENTATION_FAMILY_COLORS[tick.get_text()])
        self.label(xlabel="", ylabel="")


class NearestPartner(BasePlot):
    """Each model's most similar other model at one k: bar = shared fraction, label = partner."""

    def __init__(self, table, families, names, k, ax=None, cells=(4, 3)):
        BasePlot.__init__(self, ax=ax, cells=cells)
        self.name = f"x07_partner_k{k}"
        col = f"mean_k{k}"
        both = pd.concat([table[["model_a", "model_b", col]],
                          table.rename(columns={"model_a": "model_b", "model_b": "model_a"})
                          [["model_a", "model_b", col]]], ignore_index=True)
        self.is_available = len(both) > 0
        if not self.is_available:
            return
        best = both.loc[both.groupby("model_a")[col].idxmax()].sort_values(col, ascending=True)
        y = np.arange(len(best))
        self.ax.barh(y, best[col], color=[REPRESENTATION_FAMILY_COLORS[families[m]] for m in best.model_a])
        self.ax.set_yticks(y)
        self.ax.set_yticklabels([names[m] for m in best.model_a])
        for yi, (v, p) in enumerate(zip(best[col], best.model_b)):
            self.ax.text(v, yi, f" {names[p]}", va="center", ha="left",
                         color=REPRESENTATION_FAMILY_COLORS[families[p]])
        self.ax.set_xlim(0, min(1.0, best[col].max() * 1.8))
        family_legend(self.ax, families, loc="lower right")
        self.label(xlabel=f"Shared neighbours with closest model (top {k:,})", ylabel="")


def reference_curves(ax, table: pd.DataFrame, reference: str, color, names: dict, rank_k: int) -> None:
    """Mean shared fraction against k for one reference model paired with every other model.

    One line per partner model in ``color`` (grey), plus a dashed black chance line (k / (N - 1));
    both axes logarithmic. The partners with the highest, median and lowest shared fraction at
    ``rank_k`` are drawn on top in the colour their cell has in the heatmap (raw count at
    ``rank_k`` on :func:`overlap_log_cmap`), labelled with the partner's name in the same colour.
    Draws into ``ax`` (the caller owns the figure).
    """
    levels = sorted(int(c.split("_k")[1]) for c in table.columns if c.startswith("mean_k"))
    pairs = table[(table["model_a"] == reference) | (table["model_b"] == reference)].copy()
    pairs["partner"] = np.where(pairs["model_a"] == reference, pairs["model_b"], pairs["model_a"])
    pairs = pairs.sort_values(f"mean_k{rank_k}", ascending=False).reset_index(drop=True)
    picks = {0, len(pairs) // 2, len(pairs) - 1}  # highest, median, lowest
    cmap, norm = overlap_log_cmap()
    for i, r in pairs.iterrows():
        y = [r[f"mean_k{k}"] for k in levels]
        if i not in picks:
            ax.plot(levels, y, color=color, zorder=1)
            continue
        c = cmap(norm(r[f"mean_k{rank_k}"] * rank_k))
        ax.plot(levels, y, color=c, zorder=3)
        ax.text(levels[-1], y[-1], f"{names.get(r.partner, r.partner)} ", color=c, ha="right",
                va="bottom", zorder=4)
    # Chance: two unrelated top-k lists share k / (N - 1) of their entries on average.
    chance = [table[f"random_k{k}"].iloc[0] for k in levels]
    ax.plot(levels, chance, color="black", linestyle="--", zorder=2)
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xticks(levels)
    ax.set_xticklabels([f"{k:,}" for k in levels])
    ax.minorticks_off()
    ax.set_box_aspect(1)


# Panel c dot area (points^2) grows with log10 of the number of output dimensions, steepened so the
# wide models stand out: 2 dims ~6 pt^2, 10 ~18, 100 ~44, 1,000 ~77, 8,192 ~112 (35% of the
# 2026-12-10 sizes, on user request, 2026-12-11). Every dot keeps a thin outline.
def map_dot_area(dimensions):
    """Dot area in points^2 for a number of output dimensions (log scale, see above)."""
    return 0.35 * (12 + 40 * np.log10(np.asarray(dimensions, dtype=float)) ** 1.5)


MAP_SIZE_KEY = (10, 100, 1_000)  # dimensions shown in the size legend
MAP_LABEL_SIZE = 4  # points; user request (2026-12-10): smaller than stylia's 5 pt small font


# Construction glyph drawn inside each model's circle (points^2); a star covers less of its box, so it
# is drawn larger to look the same size.
MAP_GLYPH_AREA = 3
MAP_STAR_BOOST = 2.2


def _glyph_area(marker: str) -> float:
    return MAP_GLYPH_AREA * (MAP_STAR_BOOST if marker == "*" else 1.0)


def model_map(ax, coords: pd.DataFrame, names: dict, label_color) -> None:
    """2-D map of the models (one circle each, labelled with its name), from 2-D layout coordinates.

    ``coords`` has columns ``model_id``, ``x``, ``y``, ``dimensions``, ``signal`` and
    ``construction``. Each model is a circle filled with its signal colour and outlined in black,
    its area growing with log10(``dimensions``) (:func:`map_dot_area`); a small black glyph inside
    marks the construction (``plotting_colors``). Layout axes carry no units, so ticks are hidden; the
    data aspect is equal so distances read the same in both directions.
    """
    # Largest circles first and each glyph right above its own circle, so a small model sitting on
    # top of a large one (MACAW on the Morgan fingerprints) is never hidden.
    for z, r in enumerate(coords.sort_values("dimensions", ascending=False).itertuples()):
        ax.scatter([r.x], [r.y], s=map_dot_area(r.dimensions), marker="o",
                   c=[REPRESENTATION_SIGNAL_COLORS[r.signal]], edgecolors="black", linewidths=0.5,
                   zorder=2 + 2 * z)
        marker = REPRESENTATION_CONSTRUCTION_MARKERS[r.construction]
        ax.scatter([r.x], [r.y], s=_glyph_area(marker), marker=marker, c="black", linewidths=0,
                   zorder=3 + 2 * z)
    for r in coords.itertuples():
        ax.annotate(names.get(r.model_id, r.model_id), (r.x, r.y), xytext=(3, 3),
                    textcoords="offset points", fontsize=MAP_LABEL_SIZE, color=label_color,
                    zorder=2 + 2 * len(coords))
    # Legends: signal (circle colour) at upper left; construction (glyph) and dimensions (circle
    # size) at lower left.
    present = set(coords["signal"])
    sig = [ax.scatter([], [], s=25, marker="o", c=[REPRESENTATION_SIGNAL_COLORS[v]],
                      edgecolors="black", linewidths=0.5, label=v)
           for v in REPRESENTATION_SIGNAL_ORDER if v in present]
    leg = ax.legend(handles=sig, title="Signal", loc="upper left", frameon=False,
                    fontsize=MAP_LABEL_SIZE, title_fontsize=MAP_LABEL_SIZE + 1, labelspacing=0.3)
    ax.add_artist(leg)
    built = set(coords["construction"])
    shp = [ax.scatter([], [], s=_glyph_area(REPRESENTATION_CONSTRUCTION_MARKERS[v]),
                      marker=REPRESENTATION_CONSTRUCTION_MARKERS[v], c="black", linewidths=0, label=v)
           for v in REPRESENTATION_CONSTRUCTION_ORDER if v in built]
    shp += [ax.scatter([], [], s=map_dot_area(d), marker="o", facecolors="white",
                       edgecolors="black", linewidths=0.5, label=f"{d:,} dims") for d in MAP_SIZE_KEY]
    ax.legend(handles=shp, loc="lower left", frameon=False, fontsize=MAP_LABEL_SIZE,
              labelspacing=0.5)
    ax.set_xticks([])
    ax.set_yticks([])
    ax.set_aspect("equal", adjustable="datalim")
    ax.set_box_aspect(1)


def partner_boxes(ax, counts: pd.DataFrame, names: dict, k: int) -> None:
    """One mark per partner model: per-query shared neighbours with the reference (of top k).

    ``counts`` has a ``query`` column and one column per partner (NaN = query left out). For each
    partner, a dot at the median and a vertical line from the 5th to the 95th percentile, both in
    the colour of the partner's mean on the panel-a scale (:func:`overlap_log_cmap`). Partners are
    sorted by median, the value of the dot.
    """
    cols = [c for c in counts.columns if c != "query"]
    cols = sorted(cols, key=lambda c: counts[c].median(), reverse=True)
    cmap, norm = overlap_log_cmap()
    for i, c in enumerate(cols):
        v = counts[c].dropna().to_numpy()
        color = cmap(norm(v.mean()))
        p5, median, p95 = np.percentile(v, [5, 50, 95])
        ax.plot([i, i], [p5, p95], color=color, linewidth=1.3, solid_capstyle="round", zorder=2)
        ax.scatter([i], [median], color=color, s=40, zorder=3)
    ax.set_xticks(range(len(cols)))
    ax.set_xticklabels([names.get(c, c) for c in cols], rotation=90)
    ax.set_xlim(-0.6, len(cols) - 0.4)
    ax.set_ylim(bottom=0)
    ax.set_box_aspect(1)
