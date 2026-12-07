"""Step 14 figure — the eos19mt Fisher-enrichment matrix.

One cell per (eos19mt antibiotic class, pathogen) pair, from :mod:`eval_abx_enrichment`'s wide
odds-ratio/p-value matrices. Colour is a diverging scale on log2(odds ratio), centred on 0 (odds
ratio == 1, no association) — cool where a class is under-represented in the pathogen's top-N,
warm where it is over-represented, matching the AUROC matrix's cool-low/warm-high convention.
Some pairs have an odds ratio of exactly 0 or infinity (e.g. a class with a single non-zero
compound library-wide, which lands either entirely inside or entirely outside a pathogen's top-N)
— the colour scale is clipped at :data:`default.ABX_ENRICHMENT_LOG2OR_CAP` so these cells still
render at the scale's extreme rather than breaking the colormap, but the printed cell text is
always the TRUE odds ratio (``0``/``inf``), never the clipped colour value.

A trailing ``*``/``**``/``***`` marks the raw (unadjusted) per-cell p-value at
:data:`default.ABX_ENRICHMENT_SIG_THRESHOLDS` — a display convenience, not a multiple-testing
claim (the long-format CSV carries a Benjamini-Hochberg-adjusted column for that).
"""

import matplotlib.colors as mcolors
import numpy as np
import stylia as st
from matplotlib.cm import ScalarMappable
from matplotlib.patches import Circle, Ellipse
from mpl_toolkits.axes_grid1 import make_axes_locatable

from default import (ABX_ENRICHMENT_LOG2OR_CAP, ABX_ENRICHMENT_SIG_THRESHOLDS,
                     ORGANISM_CLASS_ORDER)
from plotting_base import BasePlot
from plotting_colors import INK, REFERENCE_LINE, distinct_colors
from plotting_utils import diverging_cmap, heatmap, merge_figure_cells, sentence_case
from plots_auroc_matrix import Y_LABEL_PAD, _MatrixPlotBase, _organism_label

#: Near-full-page footprint: 38 rows need a lot of vertical room, and the cell text (odds ratios up
#: to 5 digits plus significance asterisks) needs the full print width's worth of column room too —
#: tuned visually against the rendered figure (an initial (7.2, 3) let neighbouring cells' text run
#: into each other), not derived from the row/column counts.
CELLS = (7.2, 6)

#: Bubble-grid variant shares these across its main panel and its key panel.
BUBBLE_EDGE_COLOR = INK
BUBBLE_EDGE_LINEWIDTH = 0.5
#: Horizontal layout for the paper figure (2026-12-07, user-directed; back from a vertical trial the same
#: day): pathogens down the rows (left), shortened class names along the bottom, colour bar on the
#: right; the whole page 94 x 60 mm. The grid frame is fixed (BUBBLE_FRAME_MM, tuned so the page
#: around it comes out at that size); its cells need not be square, the bubbles stay round (their size
#: is in points). BUBBLE_CELLS is only the starting canvas.
BUBBLE_CELLS = (2.0, 3.1)
BUBBLE_FRAME_MM = (61.48, 31.6)
#: Width of the colour bar beside the grid, inches.
BUBBLE_CBAR_IN = 0.045

#: Short class names for the bubble grid (2026-12-07, user-directed: "summarise without losing
#: information"). Each drops only a word the remaining one already implies: rifamycins are
#: ansamycins, trimethoprim derivatives are aminopyrimidines, carbapenems / cephalosporins /
#: penicillins are all beta-lactams, and phosphonic acid derivatives are phosphonates. Classes not
#: listed keep :func:`_class_label`.
BUBBLE_CLASS_LABELS = {
    "aminoglycosides_aminocyclitols": "Aminoglycosides",
    # The eos19mt class is any 2- or 4-aminopyrimidine (CHEBI:38338, config/abx_class_scaffolds.csv);
    # trimethoprim is only its drawn example, so the class name is the informative part.
    "aminopyrimidines_trimethoprim_der": "Aminopyrimidines",
    "ansamycins_rifamycins_macrolides": "Ansamycins, macrolides",
    "b_lactams_all": "\u03b2-lactams (all)",
    "b_lactams_carbapenems": "Carbapenems",
    "b_lactams_cephalosporins_cephems": "Cephalosporins",
    "b_lactams_penicillins": "Penicillins",
    "phosphonic_acid_der": "Phosphonates",
    "polyketides_type_1": "Polyketides I",
    "polyketides_type_2": "Polyketides II",
    "quat_ammonium_cpds": "Quat. ammonium",
}


def _or_text(v):
    """The true odds ratio as display text — ``inf``/``0`` shown as such, never clipped."""
    if np.isnan(v):
        return ""
    if np.isinf(v):
        return "inf" if v > 0 else "0"
    if v >= 100:
        return f"{v:.0f}"
    if v >= 10:
        return f"{v:.1f}"
    return f"{v:.2f}"


def _sig_stars(p, thresholds=ABX_ENRICHMENT_SIG_THRESHOLDS):
    """``*``/``**``/``***`` for the raw p-value at each successive threshold, ``""`` if not
    significant or missing (degenerate class).
    """
    if not np.isfinite(p):
        return ""
    return "*" * sum(p < t for t in thresholds)


#: Tokens in a raw eos19mt class name (config/antibiotic_resemblance.csv's column_name, snake_case)
#: that are genuinely shortened forms rather than dictionary words — spelled out with a trailing dot
#: ("der" -> "derivative(s)", "cpds" -> "compounds") or as the acronym they actually are ("lc"/"mc"
#: -> long-/medium-chain). Everything else in these names (amino, acid, all, quat, ...) already reads
#: as a real word once de-snake-cased, so it is left alone rather than guessed at.
CLASS_LABEL_ABBREVIATIONS = {"der": "der.", "cpds": "cpds.", "lc": "LC", "mc": "MC"}


#: Class order on the bubble grid: the eos19mt order, except that a class listed here goes right after
#: the one it maps to (2026-12-07, user-directed: penams, the penicillin core, beside penicillins).
BUBBLE_CLASS_AFTER = {"penams": "b_lactams_penicillins"}


def bubble_class_order(classes):
    """``classes`` in the bubble grid's order (see :data:`BUBBLE_CLASS_AFTER`)."""
    order = [c for c in classes if c not in BUBBLE_CLASS_AFTER]
    for moved, anchor in BUBBLE_CLASS_AFTER.items():
        if moved in classes:
            order.insert(order.index(anchor) + 1 if anchor in order else len(order), moved)
    return order


def _class_label(name):
    """An eos19mt class name as natural-language axis text: underscores become spaces, known
    abbreviated tokens are rewritten (:data:`CLASS_LABEL_ABBREVIATIONS`), and the result is
    sentence-cased (:func:`plotting_utils.sentence_case`) rather than left in snake_case.
    """
    words = [CLASS_LABEL_ABBREVIATIONS.get(w, w) for w in name.split("_")]
    return sentence_case(" ".join(words))


def _bubble_area(odds_ratio, *, min_area, max_area, cap):
    """Marker area (pt^2) for one cell, from ``|log2(odds ratio)|``.

    Symmetric (2026-12-02 for the former triangles, applied to the bubbles 2026-12-06,
    user-directed): an odds ratio of 4 and of 1/4 draw the same size, so depleted (blue) cells
    carry size information as well as enriched (red) ones. The DIAMETER grows as the square of
    ``|log2 OR| / cap`` (2026-12-07, user-directed, "to try": first linear in area, which made a
    log2 OR of 5 already 71% as wide as one of 10 so the bubbles looked alike, then linear in
    diameter) and is clipped above ``cap`` — the same cap as the
    colour scale, so size and colour saturate together.
    ``+inf`` maps to ``max_area``; an odds ratio of exactly 0 has no finite effect size and maps to
    ``min_area``. A degenerate untested cell (NaN) is skipped by the caller and draws nothing.
    """
    if odds_ratio <= 0:
        return min_area
    frac = 1.0 if np.isinf(odds_ratio) else min(abs(float(np.log2(odds_ratio))), cap) / cap
    d_min, d_max = np.sqrt(min_area), np.sqrt(max_area)
    return (d_min + frac ** 2 * (d_max - d_min)) ** 2


def _sig_edge_legend(ax, x0, y, *, radius, spacing=0.3, color=None):
    """Two example circles — filled vs unfilled-with-a-coloured-edge — for the significance key.

    Mirrors :class:`AbxEnrichmentBubblePlot`'s own encoding: a significant cell is filled in its
    log2OR colour; a non-significant one is drawn hollow, with that same colour on the edge instead
    of a fill, so the colour information survives even where significance doesn't hold.

    ``x0``/``y``/``spacing`` are in the CALLER's data coordinates — both example circles must land
    within the caller's own axes limits, so pass a ``spacing`` that fits (e.g. on a 0-1 axis, not the
    literal ``1.0`` a caller might reach for as "one unit apart").
    """
    color = REFERENCE_LINE if color is None else color
    for dx, facecolor, edgecolor, label in (
        (0, color, BUBBLE_EDGE_COLOR, f"p < {ABX_ENRICHMENT_SIG_THRESHOLDS[0]}"),
        (spacing, "none", color, "n.s."),
    ):
        ax.add_patch(Circle((x0 + dx, y), radius, facecolor=facecolor, edgecolor=edgecolor,
                            linewidth=BUBBLE_EDGE_LINEWIDTH))
        ax.text(x0 + dx, y - radius * 1.6, label, ha="center", va="top", fontsize=st.FONTSIZE)


class AbxEnrichmentMatrixPlot(_MatrixPlotBase):
    """The 38 (eos19mt class) x 15 (pathogen) Fisher-enrichment matrix, with one top track for
    each pathogen's organism class (:data:`default.ORGANISM_CLASS_ORDER`) — reusing
    :class:`plots_auroc_matrix._MatrixPlotBase`'s track/colorbar chrome, on the same page-budget
    3 cm cell grid as every other matrix figure in this repo.
    """

    def __init__(self, odds_ratio, p_value, pathogens, ax=None, cells=CELLS, name=None,
                cap=ABX_ENRICHMENT_LOG2OR_CAP):
        super().__init__(ax=ax, cells=cells)
        self.name = name or "14_abx_enrichment_matrix"
        if not odds_ratio.size:
            self._unavailable()
            return

        with np.errstate(divide="ignore", invalid="ignore"):
            log2or = np.log2(odds_ratio.astype(float))
        clipped = log2or.clip(-cap, cap)

        cmap = diverging_cmap(low="cobalt", mid="white", high="crimson").copy()
        cmap.set_bad(REFERENCE_LINE)
        norm = mcolors.Normalize(vmin=-cap, vmax=cap)

        col_labels = [_organism_label(p) for p in pathogens["pathogen"]]
        row_labels = [_class_label(c) for c in odds_ratio.index]
        heatmap(self.ax, clipped, cmap=cmap, norm=norm, annotate=False, nan_color=REFERENCE_LINE,
               x_rotation=90, row_labels=row_labels, col_labels=col_labels,
               annot_fontsize=st.FONTSIZE_SMALL, aspect="auto")

        clip_arr = clipped.to_numpy()
        or_arr = odds_ratio.to_numpy()
        p_arr = p_value.to_numpy()
        for i in range(clip_arr.shape[0]):
            for j in range(clip_arr.shape[1]):
                if np.isnan(clip_arr[i, j]):
                    continue  # degenerate class: no test, nothing to print — colour marks it NaN
                light = abs(clip_arr[i, j]) >= cap * 0.5
                text = _or_text(or_arr[i, j]) + _sig_stars(p_arr[i, j])
                self.ax.text(j, i, text, ha="center", va="center",
                            fontsize=st.FONTSIZE_SMALL, color="white" if light else INK)

        self.ax.tick_params(labelsize=st.FONTSIZE_SMALL, length=0)
        self.ax.grid(False)
        self.ax.set_axisbelow(False)
        self.ax.set_xlabel("")
        self.ax.set_ylabel("")

        divider = make_axes_locatable(self.ax)
        class_colors = dict(zip(ORGANISM_CLASS_ORDER,
                                distinct_colors(len(ORGANISM_CLASS_ORDER), levels=(0.55, 0.3))))
        self._track(divider, "top", pathogens["organism_class"].tolist(), class_colors,
                   "organism_class", vertical=False)
        self._colorbar(cmap, norm, divider, label="log2(odds ratio)", continuous=True)


def save_enrichment_figure(output_dir, odds_ratio, p_value, pathogens, name=None):
    """Build the Fisher-enrichment matrix figure and merge its footprint into
    ``figure_cells.json``.
    """
    plot = AbxEnrichmentMatrixPlot(odds_ratio, p_value, pathogens, name=name)
    footprints = {}
    if plot.is_available:
        plot.save(output_dir)
        footprints[plot.name] = list(plot.cells)
        print(f"  figure: {plot.name}")
    else:
        print(f"  [skip figure] {plot.name}: empty matrix")
    return merge_figure_cells(output_dir, footprints)


class AbxEnrichmentBubblePlot(_MatrixPlotBase):
    """A bubble-grid alternative to :class:`AbxEnrichmentMatrixPlot`, drawn TRANSPOSED (2026-12-02):
    15 pathogen rows x 38 antibiotic-class columns. Each cell is a circle rather than a filled cell
    and there is no organism-class track:

    - **Colour** is the same clipped log2(odds ratio) diverging scale as the heatmap.
    - **Size** is ``|log2(odds ratio)|`` (:func:`_bubble_area`), the same rule for enriched and
      depleted cells, capped at the colour scale's own cap (2026-12-06, user-directed: the blue
      bubbles treated as the former blue triangles were). An odds ratio of exactly 0 is the smallest
      bubble.
    - **Fill** marks significance: a significant cell (raw p < the first
      :data:`default.ABX_ENRICHMENT_SIG_THRESHOLDS` bound) is filled in its log2OR colour; a
      non-significant one is left UNFILLED, with that same colour drawn as the edge instead — so the
      colour information survives even where the association isn't significant.

    No in-cell text (colour + size + the companion :class:`AbxEnrichmentBubbleKeyPlot` carry the
    value instead), which is what lets this run far more compact than the heatmap.

    Where two bubbles overlap, ``zorder`` is set INVERSELY to size, so a bigger bubble always sits
    behind a smaller one rather than covering it.
    """

    #: Largest bubble diameter as a fraction of the (measured) cell pitch. 1.3 (2026-12-06,
    #: user-directed: "more striking even if it overlaps"), up from 0.9, the former triangles'
    #: largest area; the per-cell zorder below keeps smaller neighbours on top of an overlap.
    MAX_DIAM_FRAC = 1.3

    #: All text at 6 pt (2026-12-06, user-directed), including the colourbar.
    chrome_fontsize = st.FONTSIZE
    #: Marker area (pt^2) for an odds ratio of exactly 0 — small but visible, so "tested, no
    #: association" reads differently from a degenerate untested cell (no bubble at all).
    MIN_AREA = 4.0

    def __init__(self, odds_ratio, p_value, pathogens, ax=None, cells=BUBBLE_CELLS, name=None,
                cap=ABX_ENRICHMENT_LOG2OR_CAP):
        super().__init__(ax=ax, cells=cells)
        self.name = name or "14_abx_enrichment_bubbles"
        if not odds_ratio.size:
            self._unavailable()
            return
        order = bubble_class_order(list(odds_ratio.index))
        odds_ratio, p_value = odds_ratio.loc[order], p_value.loc[order]

        with np.errstate(divide="ignore", invalid="ignore"):
            log2or = np.log2(odds_ratio.astype(float))
        clipped = log2or.clip(-cap, cap)

        cmap = diverging_cmap(low="cobalt", mid="white", high="crimson")
        norm = mcolors.Normalize(vmin=-cap, vmax=cap)

        # Transposed: pathogens are rows, antibiotic classes are columns.
        clipped, odds_ratio, p_value = clipped.T, odds_ratio.T, p_value.T
        nrows, ncols = clipped.shape
        self.frame_mm = BUBBLE_FRAME_MM
        row_labels = [_organism_label(p) for p in pathogens["pathogen"]]
        col_labels = [BUBBLE_CLASS_LABELS.get(c, _class_label(c)) for c in odds_ratio.columns]

        # Ticks/limits only — no heatmap()/imshow background, the bubbles ARE the data. Aspect is
        # free: the frame is fixed in mm and the bubbles are sized in points, so they stay round.
        self.ax.set_xlim(-0.5, ncols - 0.5)
        self.ax.set_ylim(nrows - 0.5, -0.5)  # row 0 on top, matching heatmap()'s imshow convention
        self.ax.set_xticks(range(ncols))
        self.ax.set_xticklabels(col_labels, rotation=90, ha="center")
        self.ax.set_yticks(range(nrows))
        self.ax.set_yticklabels(row_labels)
        self.ax.set_aspect("auto")
        self.ax.tick_params(labelsize=st.FONTSIZE, length=0)
        has_class = "organism_class" in pathogens
        if has_class:  # the names sit left of the class band, as in step 10's matrices
            self.ax.tick_params(axis="y", pad=Y_LABEL_PAD)
        self.ax.grid(False)
        self.ax.set_axisbelow(False)
        self.ax.set_xlabel("")
        self.ax.set_ylabel("")

        divider = make_axes_locatable(self.ax)
        if has_class:
            # Pathogen class as a colour band only, no text (2026-12-07, user-directed): step 10's
            # row band, same hues.
            class_colors = dict(zip(ORGANISM_CLASS_ORDER,
                                    distinct_colors(len(ORGANISM_CLASS_ORDER))))
            self._track(divider, "left", pathogens["organism_class"].tolist(), class_colors,
                        "class", vertical=True)
        # On the right (2026-12-07, user-directed; it sat below the grid in the vertical trial).
        cax = divider.append_axes("right", size=BUBBLE_CBAR_IN, pad=0.08)
        ticks = np.arange(-cap, cap + 0.1, 2.5)
        cb = self.fig.colorbar(ScalarMappable(cmap=cmap, norm=norm), cax=cax,
                               orientation="vertical", ticks=ticks)
        cb.ax.set_yticklabels([f"{t:g}".replace("-", "\u2212") for t in ticks])
        cb.set_label("log2(odds ratio)", fontsize=self.chrome_fontsize)
        # Ticks and outline as thin as the frame (2026-12-07, user-directed: the default 0.8 pt
        # ticks looked heavier than the 0.5 pt frame).
        frame_lw = self.ax.spines["left"].get_linewidth()
        cb.ax.tick_params(labelsize=self.chrome_fontsize, width=frame_lw)
        cb.outline.set_linewidth(frame_lw)

        # Layout must be final (including the colourbar band just carved out of self.ax) before
        # bubble radii are fixed in points. No explicit tight_layout() call here: the sibling AbxEnrichmentMatrixPlot uses the same divider-based
        # colourbar chrome with no tight_layout() and renders correctly, and an explicit call here
        # fought with it when this class also carried a top track (verified: it clipped the band off
        # the canvas) — a plain draw() is enough to force final axes positions.
        self.fig.canvas.draw()
        # The cell pitch in points is the fixed frame's, not the axes as drawn now: the page is
        # resized to frame_mm only at save, and the key's circles must match the saved bubbles.
        pitch_x = BUBBLE_FRAME_MM[0] / ncols / 25.4 * 72.0
        pitch_y = BUBBLE_FRAME_MM[1] / nrows / 25.4 * 72.0
        pitch = min(pitch_x, pitch_y)
        max_area = (self.MAX_DIAM_FRAC * pitch) ** 2
        self.max_area = max_area  # exposed so the companion key panel can match it if ever needed

        clip_arr = clipped.to_numpy()
        or_arr = odds_ratio.to_numpy()
        p_arr = p_value.to_numpy()
        cells_to_draw = []
        for i in range(nrows):
            for j in range(ncols):
                if np.isnan(clip_arr[i, j]):
                    continue  # degenerate class: no test, no bubble at all
                area = _bubble_area(or_arr[i, j], min_area=self.MIN_AREA, max_area=max_area,
                                    cap=cap)
                significant = np.isfinite(p_arr[i, j]) and p_arr[i, j] < ABX_ENRICHMENT_SIG_THRESHOLDS[0]
                cells_to_draw.append((area, i, j, significant))

        # Largest first, ascending zorder: rank 0 (the largest bubble) gets the LOWEST zorder, so a
        # big bubble always sits BEHIND any smaller one it overlaps rather than covering it — the
        # zorder is what actually guarantees this (user-directed, 2026-09-03), the descending draw
        # order is just a belt-and-braces match to it.
        cells_to_draw.sort(key=lambda t: -t[0])
        for rank, (area, i, j, significant) in enumerate(cells_to_draw):
            diameter = np.sqrt(area)  # points; matplotlib area convention, see
                                      # plotting_utils.nested_size_legend
            color = cmap(norm(clip_arr[i, j]))
            # Significant: filled in the data colour. Not significant: left UNFILLED, with that same
            # colour on the edge instead — so the colour information survives either way.
            facecolor = color if significant else "none"
            edgecolor = BUBBLE_EDGE_COLOR if significant else color
            # An ellipse in data units that is a circle on the page: one data unit is pitch_x
            # points across and pitch_y points down.
            self.ax.add_patch(Ellipse(
                (j, i), width=diameter / pitch_x, height=diameter / pitch_y, facecolor=facecolor,
                edgecolor=edgecolor, linewidth=BUBBLE_EDGE_LINEWIDTH, zorder=3 + rank))


class AbxEnrichmentBubbleKeyPlot(BasePlot):
    """Standalone key for :class:`AbxEnrichmentBubblePlot`: size for enriched (red) and depleted
    (blue) cells, the odds-ratio-0 bubble, and the significance fill. Laid out as the former
    triangle key, with circles.
    """

    #: Odds ratios shown in the key, as powers of two so the |log2| size steps are even.
    SIZE_KEY_LOG2 = (2, 5, 10)

    def __init__(self, ax=None, cells=(1.0, 2.0), max_area=None,
                 min_area=AbxEnrichmentBubblePlot.MIN_AREA, cap=ABX_ENRICHMENT_LOG2OR_CAP):
        super().__init__(ax=ax, cells=cells)
        self.name = "14_abx_enrichment_bubbles_key"
        max_area = 300.0 if max_area is None else max_area
        cmap = diverging_cmap(low="cobalt", mid="white", high="crimson")
        norm = mcolors.Normalize(vmin=-cap, vmax=cap)

        # Points-per-data-unit from the axes' real size, so markers keep their point area.
        self.ax.set_xlim(0, 2.2)
        self.ax.set_ylim(0, 1)
        self.ax.set_aspect("equal")
        self.ax.set_axis_off()
        self.fig.canvas.draw()
        bb = self.ax.get_window_extent()
        pt_to_data = 1.0 / (bb.width * 72.0 / self.fig.dpi / 2.2)

        def radius(area):
            return (np.sqrt(area) / 2.0) * pt_to_data  # matplotlib's scatter-area convention

        xs = (0.65, 0.95, 1.25)
        for x, l2 in zip(xs, self.SIZE_KEY_LOG2):
            area = _bubble_area(2.0 ** l2, min_area=min_area, max_area=max_area, cap=cap)
            for y, sign in ((0.78, 1), (0.42, -1)):
                self.ax.add_patch(Circle((x, y), radius(area), facecolor=cmap(norm(sign * l2)),
                                         edgecolor=BUBBLE_EDGE_COLOR,
                                         linewidth=BUBBLE_EDGE_LINEWIDTH))
            self.ax.text(x, 0.12, f"{2 ** l2:g}", ha="center", va="center",
                         fontsize=st.FONTSIZE)
        self.ax.text(0.0, 0.78, "OR > 1", ha="left", va="center", fontsize=st.FONTSIZE)
        self.ax.text(0.0, 0.42, "OR < 1", ha="left", va="center", fontsize=st.FONTSIZE)
        self.ax.text(0.0, 0.12, "OR or 1/OR", ha="left", va="center", fontsize=st.FONTSIZE)

        # OR = 0 bubble and the significance fill, to the right.
        self.ax.add_patch(Circle((1.65, 0.78), radius(min_area), facecolor="none",
                                 edgecolor=cmap(norm(-cap)), linewidth=BUBBLE_EDGE_LINEWIDTH))
        self.ax.text(1.75, 0.78, "OR = 0", ha="left", va="center", fontsize=st.FONTSIZE)
        _sig_edge_legend(self.ax, 1.7, 0.42, radius=0.06, spacing=0.3)


def save_enrichment_bubble_figure(output_dir, odds_ratio, p_value, pathogens, name=None):
    """Build the bubble-grid enrichment figure plus its key panel, and merge both footprints into
    ``figure_cells.json`` alongside :func:`save_enrichment_figure`'s heatmap entry.
    """
    plot = AbxEnrichmentBubblePlot(odds_ratio, p_value, pathogens, name=name)
    footprints = {}
    if plot.is_available:
        # The key's circles use the main grid's live maximum bubble area, so its sizes match the
        # bubbles actually drawn (the grid's pitch, and so its bubbles, change with its footprint).
        key = AbxEnrichmentBubbleKeyPlot(max_area=plot.max_area)
        plot.save(output_dir)
        key.save(output_dir)
        footprints[plot.name] = list(plot.cells)
        footprints[key.name] = list(key.cells)
        print(f"  figure: {plot.name}")
        print(f"  figure: {key.name}")
    else:
        print(f"  [skip figure] {plot.name}: empty matrix")
    return merge_figure_cells(output_dir, footprints)
