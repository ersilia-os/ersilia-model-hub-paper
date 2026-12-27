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


# Log colour scale of the overlap heatmap: one anchor colour per decade of shared neighbours, the
# top decade at k (all neighbours shared) and three decades below it.
def overlap_decades(k: int) -> tuple:
    """The four decade anchors of the colour scale for top-``k`` lists: k/1000, k/100, k/10, k."""
    return tuple(k / 10**e for e in (3, 2, 1, 0))


def decade_colors() -> list:
    """Colours for the four decades of :func:`overlap_decades`: periwinkle, turquoise, amber,
    crimson (user choice, 2026-12-10: purple at the bottom decade, red at k)."""
    return [hue("periwinkle"), hue("turquoise"), hue("amber"), hue("crimson")]


def overlap_log_cmap(k: int = 10_000):
    """``(cmap, norm)`` for a log scale from k/1000 to k shared neighbours, one colour per decade;
    values below k/1000 are clipped to the bottom colour (purple)."""
    colors = decade_colors()
    cmap = mcolors.LinearSegmentedColormap.from_list("overlap_decades", colors)
    cmap.set_under(colors[0])
    decades = overlap_decades(k)
    return cmap, mcolors.LogNorm(vmin=decades[0], vmax=decades[-1])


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


def alternate_row_labels(ax, labels: list, sides=("left", "right")) -> None:
    """Label rows 0..n-1 alternately on the left (even rows) and on the right (odd rows).

    Each label gets two rows of height, so ~50 rows still fit at stylia's 5 pt. Row i sits at y = i.
    ``sides`` picks which of the two sets is drawn: two panels side by side can share the job, one
    showing the even rows on its left and the other the odd rows on its right.
    """
    rows = np.arange(len(labels))
    fontsize = ax.yaxis.get_ticklabels()[0].get_fontsize() if ax.yaxis.get_ticklabels() else None
    if "left" in sides:
        ax.set_yticks(rows[::2], [labels[i] for i in rows[::2]])
        ax.tick_params(axis="y", length=2)
    else:
        ax.set_yticks([])
    if "right" in sides:
        right = ax.secondary_yaxis("right")
        right.set_yticks(rows[1::2], [labels[i] for i in rows[1::2]])
        right.tick_params(labelsize=fontsize, length=2)


class OverlapHeatmap(BasePlot):
    """Clustered model x model heatmap of the mean number of shared neighbours at one k.

    ``matrix`` holds mean shared fractions (as in the pair table); they are shown as raw counts,
    fraction x k, i.e. how many of each query's top-k neighbours the two models have in common on
    average. Log colour scale (see :func:`overlap_log_cmap`); plain black labels.
    """

    def __init__(self, matrix, k, ax=None, cells=(3, 3), annotate=True, label_sides=("left", "right")):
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
        cmap, norm = overlap_log_cmap(k)
        heatmap(self.ax, off, cmap=cmap, norm=norm, annotate=annotate, value_fmt="{:,.0f}",
                text_light_when=lambda v: v < 100, aspect="auto", nan_color="white",
                x_rotation=90)
        # Redraw the cells as vector squares (pcolormesh), so each cell stays editable in the PDF:
        # imshow is always stored as an image (user request 2026-12-17). Same colours and limits.
        image = self.ax.images[0]
        xlim, ylim = self.ax.get_xlim(), self.ax.get_ylim()
        edges = np.arange(len(off) + 1) - 0.5
        cells = self.ax.pcolormesh(edges, edges, image.get_array(), cmap=image.get_cmap(),
                                   norm=image.norm, edgecolors="face", linewidth=0.1)
        image.remove()
        self.ax.set_xlim(xlim)
        self.ax.set_ylim(ylim)
        self.ax.set_box_aspect(1)
        # Symmetric matrix in the same order on both axes: the row labels name the columns too.
        self.ax.set_xticks([])
        labels = list(matrix.index)
        alternate_row_labels(self.ax, labels, label_sides)
        self.ax.grid(False)  # no grid lines over the cells (user request, 2026-12-11)
        # Horizontal colour bar below the matrix (user request, 2026-12-11; briefly on top).
        cax = self.ax.inset_axes([0.0, -0.06, 1.0, 0.022])  # thinner bar (user request, 2026-12-11)
        cax.set_in_layout(True)  # so tight_layout leaves room for the bar and its label
        cbar = self.fig.colorbar(cells, cax=cax, orientation="horizontal",
                                 ticks=overlap_decades(k), format="{x:,.0f}")
        # matplotlib rasterises long colour bars; keep it vector, with edges in each step's own
        # colour so no hairline seams show between the steps.
        cbar.solids.set_rasterized(False)
        cbar.solids.set_edgecolor("face")
        cbar.solids.set_linewidth(0.1)
        cbar.minorticks_off()
        cax.tick_params(axis="x", length=1)  # short ticks on the bar (user request, 2026-12-11)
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
    cmap, norm = overlap_log_cmap(rank_k)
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


# Map dot area (points^2) grows with log10 of the number of output dimensions, steepened so the
# size key reads clearly (user request, 2026-12-11: 10 dims smaller, 1,000 larger): 10 dims
# ~10 pt^2, 100 ~40, 1,000 ~101, 8,192 ~187 (was 18, 44, 77, 112). Every dot keeps a thin outline.
def map_dot_area(dimensions):
    """Dot area in points^2 for a number of output dimensions (log scale, see above)."""
    return 3 + 7 * np.log10(np.asarray(dimensions, dtype=float)) ** 2.4


MAP_SIZE_KEY = (10, 100, 1_000)  # dimensions shown in the size legend
# Legends at stylia's small font, 5 pt (user decision 2026-12-11; were 4 pt, briefly 6 pt).
MAP_LEGEND_SIZE = stylia.FONTSIZE_SMALL


# Construction glyph drawn inside each model's circle (points^2); a star covers less of its box, so it
# is drawn larger to look the same size.
MAP_GLYPH_AREA = 3
MAP_STAR_BOOST = 2.2


def _glyph_area(marker: str) -> float:
    return MAP_GLYPH_AREA * (MAP_STAR_BOOST if marker == "*" else 1.0)


def highlight_group(ax, xy: np.ndarray, color, pad: float, label: str | None = None,
                    offset=(0, 10)) -> None:
    """Shade the padded convex hull of the points ``xy`` behind the map's circles.

    Each point is replaced by a ring of radius ``pad`` (data units) before taking the hull, so the
    shaded area clears the circles and has rounded corners. ``label``, if given, is written
    ``offset`` points from the area's highest point and joined to it by a thin line.
    """
    from scipy.spatial import ConvexHull

    angles = np.linspace(0, 2 * np.pi, 48, endpoint=False)
    ring = np.c_[np.cos(angles), np.sin(angles)] * pad
    cloud = (xy[:, None, :] + ring[None, :, :]).reshape(-1, 2)
    hull = cloud[ConvexHull(cloud).vertices]
    ax.fill(hull[:, 0], hull[:, 1], color=color, alpha=0.18, linewidth=0, zorder=1)
    if label is not None:
        top = hull[hull[:, 1].argmax()]
        # Anchored on the side facing the area, so the line ends at the text, not across it.
        _callout(ax, label, top, offset, ha="left" if offset[0] >= 0 else "right", zorder=1000)


def _callout(ax, text, xy, offset, ha, zorder, rad=0.3) -> None:
    """Text ``offset`` points from ``xy``, joined to it by a thin curved line drawn behind the
    circles (user request, 2026-12-11); the text itself is drawn at ``zorder``."""
    ax.annotate("", xy, xytext=offset, textcoords="offset points", zorder=1.5,
                arrowprops={"arrowstyle": "-", "color": "black", "linewidth": 0.4,
                            "connectionstyle": f"arc3,rad={rad}", "shrinkA": 1, "shrinkB": 0})
    ax.annotate(text, xy, xytext=offset, textcoords="offset points", ha=ha, va="center",
                fontsize=MAP_LEGEND_SIZE, zorder=zorder,
                bbox={"boxstyle": "square,pad=0.1", "facecolor": "none", "edgecolor": "none"})


def model_map(ax, coords: pd.DataFrame, highlights=(), callouts=None) -> None:
    """2-D map of the models (one circle each), from 2-D layout coordinates.

    ``coords`` has columns ``model_id``, ``x``, ``y``, ``dimensions``, ``signal`` and
    ``construction``. Each model is a circle filled with its signal colour and outlined in black,
    its area growing with log10(``dimensions``) (:func:`map_dot_area`); a small black glyph inside
    marks the construction (``plotting_colors``). Layout axes carry no units, so ticks are hidden; the
    data aspect is equal so distances read the same in both directions.

    ``highlights`` is a sequence of ``(model_ids, color, label, offset)``: each group's region is
    shaded (:func:`highlight_group`) and, unless ``label`` is None, labelled ``offset`` points from
    its highest point. ``callouts`` maps a model ID to a text offset in points, optionally with a
    third value for the line's curvature (default 0.3): that model's ID is written there, joined
    to its circle by a curved line.
    """
    span = max(np.ptp(coords["x"]), np.ptp(coords["y"]))
    for ids, color, label, offset in highlights:
        group = coords[coords["model_id"].isin(ids)]
        highlight_group(ax, group[["x", "y"]].to_numpy(), color, pad=0.06 * span, label=label,
                        offset=offset)
    # Largest circles first and each glyph right above its own circle, so a small model sitting on
    # top of a large one (MACAW on the Morgan fingerprints) is never hidden.
    for z, r in enumerate(coords.sort_values("dimensions", ascending=False).itertuples()):
        ax.scatter([r.x], [r.y], s=map_dot_area(r.dimensions), marker="o",
                   c=[REPRESENTATION_SIGNAL_COLORS[r.signal]], edgecolors="black", linewidths=0.5,
                   zorder=2 + 2 * z)
        marker = REPRESENTATION_CONSTRUCTION_MARKERS[r.construction]
        ax.scatter([r.x], [r.y], s=_glyph_area(marker), marker=marker, c="black", linewidths=0,
                   zorder=3 + 2 * z)
    # No model labels on the map (user request, 2026-12-11).
    # The circle-size key sits inside the plot, top right (user request, 2026-12-11).
    size = [ax.scatter([], [], s=map_dot_area(d), marker="o", facecolors="white",
                       edgecolors="black", linewidths=0.5, label=f"{d:,} dims") for d in MAP_SIZE_KEY]
    ax.add_artist(ax.legend(handles=size, loc="upper right", frameon=False,
                            fontsize=MAP_LEGEND_SIZE, labelspacing=0.3, handletextpad=0.6,
                            borderpad=0.6))
    for model_id, callout in (callouts or {}).items():
        offset, rad = (callout[:2], callout[2]) if len(callout) == 3 else (callout, 0.3)
        r = coords.set_index("model_id").loc[model_id]
        _callout(ax, model_id, (r.x, r.y), offset, ha="left" if offset[0] >= 0 else "right",
                 zorder=2 + 2 * len(coords), rad=rad)
    # Signal and construction share one legend below the plot box, in three columns of four:
    # signal colours over the first two, construction glyphs in the third.
    # Matplotlib fills legend columns top to bottom, so short columns are padded with blanks.
    present = set(coords["signal"])
    sig = [ax.scatter([], [], s=25, marker="o", c=[REPRESENTATION_SIGNAL_COLORS[v]],
                      edgecolors="black", linewidths=0.5, label=v)
           for v in REPRESENTATION_SIGNAL_ORDER if v in present]
    built = set(coords["construction"])
    shp = [ax.scatter([], [], s=_glyph_area(REPRESENTATION_CONSTRUCTION_MARKERS[v]),
                      marker=REPRESENTATION_CONSTRUCTION_MARKERS[v], c="black", linewidths=0, label=v)
           for v in REPRESENTATION_CONSTRUCTION_ORDER if v in built]
    blank = ax.scatter([], [], s=0, label=" ")
    rows = 4
    columns = [sig[:rows], sig[rows:], shp]
    handles = [h for col in columns for h in (col + [blank] * (rows - len(col)))]
    ax.legend(handles=handles, ncol=len(columns), loc="upper center", bbox_to_anchor=(0.5, -0.1),
              frameon=False, fontsize=MAP_LEGEND_SIZE, labelspacing=0.4, columnspacing=1.0,
              handletextpad=0.3)
    ax.set_xticks([])
    ax.set_yticks([])
    ax.set_aspect("equal", adjustable="datalim")
    ax.set_box_aspect(1)


def gradient_line(ax, lo: float, hi: float, at: float, cmap, norm, vertical: bool, linewidth=1.3):
    """A line from ``lo`` to ``hi`` (log-spaced) at position ``at``, coloured along its length by its
    own value on ``cmap``/``norm``: many short segments, each in the colour of its midpoint."""
    from matplotlib.collections import LineCollection

    v = np.logspace(np.log10(max(lo, norm.vmin / 10)), np.log10(max(hi, norm.vmin / 10)), 60)
    pos = np.full(len(v), at)
    pts = np.column_stack([pos, v] if vertical else [v, pos])
    segs = np.stack([pts[:-1], pts[1:]], axis=1)
    ax.add_collection(LineCollection(segs, colors=cmap(norm(np.sqrt(v[:-1] * v[1:]))),
                                     linewidths=linewidth, capstyle="round", zorder=2))
    ax.update_datalim(pts)  # add_collection does not autoscale on its own
    ax.autoscale_view()


def partner_boxes(ax, counts: pd.DataFrame, names: dict, k: int) -> None:
    """One mark per partner model: per-query shared neighbours with the reference (of top k).

    ``counts`` has a ``query`` column and one column per partner (NaN = query left out). For each
    partner, a dot at the median in the median's colour and a vertical line from the 5th to the 95th
    percentile coloured along its length by y, both on the panel-a scale (:func:`overlap_log_cmap`),
    as in :func:`row_distributions`. Partners are sorted by median, the value of the dot.
    """
    cols = [c for c in counts.columns if c != "query"]
    cols = sorted(cols, key=lambda c: counts[c].median(), reverse=True)
    cmap, norm = overlap_log_cmap(k)
    shrink = min(1.0, 25 / len(cols)) ** 0.5  # milder than 25/n, so marks stay readable
    for i, c in enumerate(cols):
        v = counts[c].dropna().to_numpy()
        p5, median, p95 = np.percentile(v, [5, 50, 95])
        # Same colouring as panel b: the line changes colour along y, the dot is the median's colour.
        # Marks thin out with more partners: 1.3 pt lines and 40 pt^2 dots at 25 partners or fewer.
        gradient_line(ax, p5, p95, i, cmap, norm, vertical=True, linewidth=1.7 * shrink)
        ax.scatter([i], [median], color=cmap(norm(median)), s=40 * shrink**2, zorder=3)
    ax.set_xticks(range(len(cols)))
    ax.set_xticklabels([names.get(c, c) for c in cols], rotation=90)
    ax.set_xlim(-0.6, len(cols) - 0.4)
    ax.set_ylim(bottom=0)
    ax.set_box_aspect(1)


def row_distributions(ax, matrix: pd.DataFrame, k: int, label_sides=("left", "right")) -> None:
    """One row per model, in ``matrix`` order: its mean shared neighbours with every other model.

    ``matrix`` holds mean shared fractions (as for :class:`OverlapHeatmap`, same order), shown as
    counts out of top ``k``; the diagonal is ignored. For each model, a line from the 5th to the
    95th percentile of its values with the other models, coloured along its length by x on the
    panel-a scale (:func:`overlap_log_cmap`), and a dot at the median in the median's colour. Log x
    axis over the colour bar's range; rows line up with the heatmap rows (labels as there).
    """
    cmap, norm = overlap_log_cmap(k)
    counts = matrix.to_numpy(dtype=float) * k
    np.fill_diagonal(counts, np.nan)
    for i, row in enumerate(counts):
        v = row[np.isfinite(row)]
        p5, median, p95 = np.percentile(v, [5, 50, 95])
        gradient_line(ax, p5, p95, i, cmap, norm, vertical=False)
        ax.scatter([median], [i], color=cmap(norm(median)), s=12, zorder=3, edgecolors="none")
    decades = overlap_decades(k)
    ax.set_xscale("log")
    ax.set_xlim(decades[0], decades[-1])
    ax.set_xticks(decades, [f"{d:,.0f}" for d in decades])
    ax.minorticks_off()
    ax.tick_params(axis="x", length=5)  # longer decade ticks (user request, 2026-12-11)
    ax.set_ylim(len(counts) - 0.5, -0.5)  # row 0 at the top, as in the heatmap
    alternate_row_labels(ax, list(matrix.index), label_sides)
    # Grid on every row and every x decade, below the marks (user request, 2026-12-11). Drawn as
    # plain lines in stylia's grid style: the row labels sit on alternate rows only, and minor ticks
    # on the labelled rows are dropped by matplotlib, so a tick-based grid would skip rows.
    ref = ax.xaxis.get_gridlines()[0]  # the panel's own stylia grid line, so b matches c
    style = {"color": ref.get_color(), "linewidth": ref.get_linewidth(), "alpha": ref.get_alpha(),
             "zorder": 0}
    ax.grid(False)
    for i in range(len(counts)):
        ax.axhline(i, **style)
    for d in decades:
        ax.axvline(d, **style)
    ax.set_box_aspect(1)
