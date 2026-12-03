"""Plot classes and the figure entry point for script 01 (model metadata, Figure 1).

Mirrors ``zairachem/report/plots.py`` (one class per plot type, all subclassing
:class:`plotting_base.BasePlot`). ``save_metadata_figures`` renders each Figure 1 panel as its own
figure and saves it as both PNG and vector PDF; ``tools/assemble_figure1.py`` lays them out.
"""

import json
import math
import os

import numpy as np
import matplotlib
import matplotlib.patches as mpatches
import stylia

from plotting_base import BasePlot, CELL_MM
from plotting_colors import (TASK_COLORS, SUBTASK_COLORS, BIOAREA_GROUP_COLORS,
                             PUBLICATION_TYPE_ORDER, PUBLICATION_TYPE_COLORS,
                             ARCH_COLORS, ARCH_DISPLAY, LICENSE_CLASS_COLORS, REFERENCE_LINE)
from plotting_utils import box_with_jitter, stacked_hbar
from default import RANDOM_SEED, RUNTIME_BATCH, RUNTIME_COLUMN

# --------------------------------------------------------------------------------------
# Figure 1 sizes. Each panel is saved at its true size; tools/assemble_figure1.py lays them out on a
# 180 mm page in two columns: a (schematic) over f (technical row) on the left, and b (waffle) beside
# c over d (subtask bars), then e (four donuts), over g (timeline, step 01b) on the right. Defined
# above the classes because some are default arguments, which are evaluated at import time.
# --------------------------------------------------------------------------------------
# Default footprint of a single technical panel: 45 mm (1.5 cells) square.
SMALL_SQUARE = (1.5, 1.5)

FIG1_WAFFLE_COLS = 16           # 244 models in 16 rows: a square grid
FIG1_WAFFLE_LEGEND_COLS = 2
FIG1_WAFFLE_WIDTH_MM = 43.0     # saved page width of the waffle (b); it saves at 43.0 x 50.5 mm
FIG1_WAFFLE_HEIGHT_MM = 53.0    # its figure height budget
FIG1_STACK_WIDTH_MM = 42.25     # c and d: wide enough to reach left to just right of their letters
FIG1_STACK_HEIGHT_MM = 50.1     # c and d together: c's frame at b's top, d's x axis at b's last
                                # row of squares, ~5 mm between them
FIG1_TECH_ROW_WIDTH_MM = 81.5   # f: leaves room for the letter and names of g, whose left axis line
                                # is aligned with b and e
FIG1_BOTTOM_ROW_HEIGHT_MM = 30.0
FIG1_RANGE_TICKS_EXTRA_MM = 4.0  # depth the tilted output-dimension range labels add
# f's plots are ~19 mm wide, narrower than the longest metric names, so those are shortened (the
# 100-molecule runtime batch goes in the caption).
FIG1_TECH_LABELS = {f"runtime_{RUNTIME_BATCH}": "Runtime (s)", "image_size": "Image size (MB)"}

_SAVE_PAD_MM = 1.3              # margin saving adds around a figure
_PLACED_AXES_PAD_MM = 5.08      # same, for an axes placed by hand to fill the figure (0.1 inch a side)
# The donuts' rings fill their axes, so they use a smaller save margin than matplotlib's 0.1 inch.
_TIGHT_PAD_IN = 0.03
# What a panel saved with _TIGHT_PAD_IN instead of matplotlib's 0.1 inch loses on each axis, in mm.
# The technical row (f) is declared this much larger per panel, so it still saves at its size.
_TIGHT_PAD_LOSS_MM = 2 * (0.1 - _TIGHT_PAD_IN) * 25.4

# The four donut panels are one family: same ring, same legend-beneath treatment, same total in the
# hole. The ring is the widest thing in each panel, so the crop width is the ring's own diameter plus
# a measured tight-bbox pad. NOTE calibrate that pad against a FULL script run, never an isolated one:
# stylia wipes matplotlib's font cache on import, so the first figure of a process draws with fallback
# text metrics and measures ~0.6 mm small.
DONUT_WIDTH_MM = 23.0
_DONUT_CROP_PAD_MM = 1.23
_DONUT_LEGEND_ROW_MM = 2.5     # per legend entry, measured


#: Rendered outer diameter of every donut's ring, in mm: as large as four in a row allow between
#: Figure 1's left and right alignment lines. Pinned rather than inherited, because otherwise the ring
#: is a side effect of how long the legend text happens to be (``tight_layout`` shrinks the axes to
#: fit a wider legend). Must stay at or below the narrowest natural axes width, or the ring overflows
#: its axes and is clipped. See :meth:`DonutPlot._place_ring_axes`.
DONUT_RING_MM = 19.0


def _donut_cells(n_legend_rows):
    """``(rows, cols)`` for a donut panel with ``n_legend_rows`` entries beneath the ring.

    Height tracks the legend rather than being fixed: the ring is square and width-bound, so the panel
    is ring + legend band. **A two-entry donut therefore comes out shorter than a four-entry one**, so
    align the set on the rings, not on the panel boxes. Declaring roughly the right height matters
    because the legend is anchored below the axes: over-declare and ``tight_layout`` opens a gap
    between ring and key.
    """
    cols = (DONUT_WIDTH_MM - _DONUT_CROP_PAD_MM) / CELL_MM
    rows = (DONUT_WIDTH_MM + n_legend_rows * _DONUT_LEGEND_ROW_MM) / CELL_MM
    return (rows, cols)


#: Layout dpi for a standalone StackedFieldBarPlot, raised from matplotlib's 100.
#:
#: Nothing to do with output resolution — the PDF is vector and stylia sets the PNG's dpi on save.
#: This is about the LAYOUT GRID: matplotlib's canvas is a whole number of pixels, so every size the
#: layout can express is a multiple of one pixel — **0.254 mm at dpi 100**. Two panels sized to draw
#: bars of the same thickness (see :func:`_stack_axes_heights`) need a specific, non-round split of
#: the height between them, and on a 0.254 mm grid the nearest achievable split leaves the two bars
#: **1.8% apart**, which no choice of constants can improve. At 600 the grid is 0.042 mm and the same
#: solve lands inside 0.3%.
#:
#: Set on this class only, so the rest of the figure's carefully calibrated crops are untouched — a
#: global dpi change would shift every measured panel size in the repo by up to a quarter of a mm.
_LAYOUT_DPI = 600


class StackedFieldBarPlot(BasePlot):
    """A metadata field's value counts as horizontal bars, SEGMENTED by Subtask.

    A bar's total length is exactly the field's own count, while the segments say which subtasks make
    up that total — so Source Type and Output stop being independent of the task breakdown and the
    reader gets the joint distribution from one panel instead of cross-referencing two.

    Segment colour is the subtask palette, NOT a palette of its own: the field itself is encoded by
    the bar's position/label, so spending a second colour dimension on it would be redundant.

    Parameters
    ----------
    table  : wide DataFrame of model counts. Index = field values, ordered top-to-bottom as
             drawn; columns = segment labels in stacking order (left to right).
    colors : dict segment label -> colour; must cover every column of ``table``.
    name   : output file stem (e.g. ``"source_type_by_subtask"``).
    legend_kw : kwargs forwarded to the swatch legend, or ``None`` for **no legend** — which is what
             both panels here pass, since the waffle beside them is the shared subtask key. ``{}``
             gives the primitive's defaults.
    xlim   : count-axis limits, or ``None`` to autoscale (the normal case here — the two panels are
             NOT on a shared scale, so each one's axis runs to its own longest bar).
    show_xlabel : ``False`` drops the ``"Number of models"`` axis title while keeping the tick labels,
             so a stacked pair states the quantity once instead of twice. The panel keeps a fully
             readable count axis of its own, unlike hiding the ticks as well: it just borrows the
             wording from its partner. Worth ~3.3 mm of the fixed tick+label band.
    cells  : footprint on the reference grid as ``(rows, cols)``.
    """

    def __init__(self, ax=None, table=None, colors=None, name="stacked_field",
                 legend_kw=None, xlim=None, cells=(2, 2), show_xlabel=True):
        # The layout dpi has to be in force when the figure is CREATED — it is what sets the pixel
        # grid every later size is quantised onto. Setting it afterwards does not re-quantise.
        with matplotlib.rc_context({"figure.dpi": _LAYOUT_DPI}):
            BasePlot.__init__(self, ax=ax, cells=cells)
        self.name = name
        segments = list(table.columns)
        # stacked_hbar wants one {segment: value} dict per row. Its xlim default of (0, 1) is for
        # fraction stacks, so pass the count axis through explicitly (None = autoscale).
        rows = [row.to_dict() for _, row in table.iterrows()]
        stacked_hbar(self.ax, list(table.index), rows, segments, colors, xlim=xlim)
        if legend_kw is not None:
            self.legend({s: colors[s] for s in segments}, **legend_kw)
        # Tick labels always stay — each panel autoscales to its own longest bar, so it needs its own
        # readable numbers. Only the axis TITLE is optional, so a stacked pair says what is being
        # counted once rather than twice.
        self.label(xlabel="Number of models" if show_xlabel else "", ylabel="", title=name)
        self.n_bars = len(table)
        self.show_xlabel = show_xlabel
        self.bar_mm = self.pitch_mm = self.axes_h_mm = self.fig_h_mm = None

    def measure_geometry(self):
        """Drawn bar thickness, row pitch and axes height in mm. Call BEFORE ``save`` closes the figure.

        Measured off the *rendered* axes rather than computed from the sizing constants, because that
        is the only check that catches those constants drifting: a stacked pair sized for equal bar
        thickness (see :func:`_stack_cells`) is only equal if the fixed furniture bands the solver
        subtracts are still what the renderer actually spends. Pitch is one data unit through
        ``transData`` and thickness is a segment patch's own height. ``fig_h_mm - axes_h_mm`` is what
        re-calibrates ``_AXES_BAND_MM``, and it is measured against the FIGURE, not the footprint: the
        figure is the footprint quantised onto the canvas pixel grid, so the footprint is the one size
        in the chain that no band is constant against.

        Sets ``self.pitch_mm`` / ``self.bar_mm`` / ``self.axes_h_mm`` / ``self.fig_h_mm``. The panel's
        page size is NOT measured here — that is ``plotting_base.pdf_page_mm`` on the saved file, since
        the pre-save estimate is ~1.2 mm short on width.
        """
        import matplotlib.pyplot as plt

        plt.figure(self.fig.number)
        plt.tight_layout()
        self.fig.canvas.draw()
        px_mm = 25.4 / self.fig.dpi
        t = self.ax.transData
        self.pitch_mm = abs(t.transform((0, 1))[1] - t.transform((0, 0))[1]) * px_mm
        self.bar_mm = (self.ax.patches[0].get_window_extent().height * px_mm
                       if self.ax.patches else 0.0)
        self.axes_h_mm = self.ax.get_window_extent().height * px_mm
        self.fig_h_mm = self.fig.get_size_inches()[1] * 25.4
        return self.pitch_mm, self.bar_mm, self.axes_h_mm


class _HorizontalTaskPanel(BasePlot):
    """Shared scaffolding for a panel in the horizontal task row (see ``_box_row_cells``).

    Owns the two things every panel in that row must do identically, so a panel cannot drift out of
    register with its neighbours: the **task axis** (tasks down the y axis, first on top, tick labels
    only on the leftmost panel) and the **label-fit measurement** the entry point reports.

    Subclasses draw their marks against integer y positions ``0..len(tasks)-1`` and then call
    :meth:`_task_axis`.
    """

    def _task_axis(self, tasks, show_y, xlabel, log=True):
        ax = self.ax
        if log:
            ax.set_xscale("log")
        ax.set_ylim(len(tasks) - 0.5, -0.5)      # inverted: first task on top
        ax.set_yticks(range(len(tasks)))
        ax.set_yticklabels(tasks if show_y else [""] * len(tasks))
        if getattr(self, "xlabel_as_title", False):
            # The metric name goes above the axes instead of below, at the size an axis label would
            # have.
            self.label(xlabel="", ylabel="", title=self.name)
            ax.set_title(xlabel, fontsize=ax.xaxis.label.get_size())
        else:
            self.label(xlabel=xlabel, ylabel="", title=self.name)

    def save(self, output_dir):
        # Panels of one row butt against each other, so matplotlib's 0.1 inch margin on each side
        # shows up as blank space between the plots; the donuts use the same smaller margin.
        with matplotlib.rc_context({"savefig.pad_inches": _TIGHT_PAD_IN}):
            super().save(output_dir)

    def measure_fit(self):
        """Measure the drawn axes and xlabel widths in mm; call BEFORE ``save`` closes the figure.

        The metric label is centred under the axes, so one wider than the axes overhangs it and
        *sets* the tight-crop width — silently blowing the row's width budget, which is split on the
        assumption that the axes is the widest thing in each panel. Sets ``self.axes_mm`` and
        ``self.xlabel_mm`` so the entry point can report the margin and the check stays visible on
        every run instead of being rediscovered from a broken layout.
        """
        import matplotlib.pyplot as plt

        plt.figure(self.fig.number)
        plt.tight_layout()
        self.fig.canvas.draw()
        r = self.fig.canvas.get_renderer()
        self.axes_mm = self.ax.get_window_extent().width / self.fig.dpi * 25.4
        label = (self.ax.title if getattr(self, "xlabel_as_title", False)
                 else self.ax.xaxis.get_label())
        self.xlabel_mm = label.get_window_extent(r).width / self.fig.dpi * 25.4
        return self.axes_mm, self.xlabel_mm


class TaskMetricBoxPlot(_HorizontalTaskPanel):
    """One HORIZONTAL box-with-dots per Task for a per-model technical metric.

    Tasks run down the y axis (first on top, as everywhere else in the repo) and the metric runs
    along a log x axis. Three of these sit side by side as one row — runtime, image size and output
    dimension — sharing the task axis, so only the leftmost panel draws its tick labels
    (``show_y``). See ``_box_row_cells`` for how the row's widths are split.

    Values ``<= 0`` are treated as NOT MEASURED, because Airtable stores a ``-1`` sentinel for a
    benchmark that was never run. They are skipped rather than imputed. ``self.coverage`` records
    ``{task: (n_measured, n_total)}``, which the caller prints and writes to
    ``technical_metrics_summary.csv``.

    **The per-task n is NOT in the tick labels**, unlike the earlier vertical version of this panel.
    A shared axis can carry only one label set, and coverage differs per metric (runtime is
    131/59/13, image size and output dimension are both 133/60/25), so a single labelled ``n`` would
    be wrong for two panels out of three. It lives in the summary CSV and the run log instead — **a
    caption must state that the runtime box for Sampling rests on 13 of 25 models.**

    A Task with **no** measurements still gets its slot, marked "not measured" in the neutral colour
    instead of being dropped: an absent box is information, an absent category is a misreading.

    The metric axis is logarithmic by default — all three metrics span more than a decade (runtime
    16-1626 s, image size 290-10242 MB, output dimension 1-5000) and a linear axis flattens the bulk
    of each distribution against the floor.

    Parameters
    ----------
    df       : the (Status == "Ready") metadata DataFrame.
    column   : the metric column to draw.
    name     : output file stem.
    xlabel   : metric-axis label, including units.
    log      : logarithmic metric axis (default True).
    show_y   : ``False`` hides the task tick labels (keeping the tick marks) for the second and third
               panels of the row, which read off the first. Such a panel **cannot be placed on its
               own** — it has no category axis.
    cells    : footprint on the reference grid as ``(rows, cols)``.
    """

    #: Box body and swarm geometry, in category-axis data units (1.0 = one task row). The swarm band
    #: is as wide as the box on purpose: these panels are ~6 mm per row, and at the old 0.10 jitter
    #: 133 Annotation points piled into a ~1 mm line. The box is unfilled (house style), so the
    #: swarm is what carries the distribution and the box only marks the quartiles.
    _BOX_WIDTH = 0.5
    _JITTER = 0.20

    def __init__(self, ax=None, df=None, column=None, name="task_metric", xlabel="",
                 log=True, show_y=True, cells=SMALL_SQUARE, xlabel_as_title=False):
        BasePlot.__init__(self, ax=ax, cells=cells)
        self.name = name
        self.xlabel_as_title = xlabel_as_title
        ax = self.ax
        rng = np.random.default_rng(RANDOM_SEED)

        tasks = [t for t in TASK_COLORS if (df["Task"] == t).any()]
        self.coverage = {}
        for i, task in enumerate(tasks):
            sub = df.loc[df["Task"] == task, column]
            vals = sub[sub > 0].to_numpy(dtype=float)
            self.coverage[task] = (len(vals), len(sub))
            if len(vals):
                box_with_jitter(ax, vals, i, TASK_COLORS[task], vert=False,
                                width=self._BOX_WIDTH, jitter_width=self._JITTER,
                                rng=rng, point_size=3, point_alpha=0.55)
            else:
                # Keep the slot. Placed mid-width in axes coordinates (get_yaxis_transform: axes x,
                # data y) so it sits where the box would have been, needing no x value on a log scale.
                ax.text(0.5, i, "not measured", ha="center", va="center",
                        transform=ax.get_yaxis_transform(), fontsize=stylia.FONTSIZE_SMALL,
                        color=REFERENCE_LINE)

        self._task_axis(tasks, show_y, xlabel, log=log)


def _decade_range_label(k):
    """Compact range of the decade bin [10^k, 10^(k+1)): "1–9", "10–99", "100–999", "1k–10k"."""
    lo, hi = 10 ** k, 10 ** (k + 1)
    if lo >= 1000:
        return f"{lo // 1000:,}k–{hi // 1000:,}k"
    return f"{lo:,}–{hi - 1:,}"


class TaskOutputDimensionCirclesPlot(_HorizontalTaskPanel):
    """Output Dimension per Task as **decade-binned, area-proportional circles**.

    A drop-in replacement for the box-and-swarm version of this panel: same task axis, same
    horizontal shape, same footprint. The swarm was the wrong mark for this column — Output Dimension
    is heavily **tied** (68 of 133 Annotation models output a single value and 102 of them fall in the
    1-9 bin; 100 and 1000 recur across Representation and Sampling), so jittered points piled onto a
    handful of x positions and the visual density said more about the jitter than about the data.

    Binning by decade replaces overplotting with an explicit count: one circle per (task, decade),
    **area proportional to the number of models**, drawn at the bin's *geometric centre* so it sits
    between the two decade ticks that bound it rather than on top of one of them — a circle on the
    10² tick would read as "exactly 100", which is a real value in this column.

    *Area, not diameter, carries the count* — the perceptually correct choice for a count, and the
    same convention as every other sized mark in the repo. The 10 non-empty bins span 2 to 102
    models, a 51x range, which is a 7.1x range in diameter; ``_MAX_DIAMETER_MM`` pins the largest
    circle just inside the row pitch, leaving the smallest at ~0.7 mm. There is **no in-panel size
    key** — at 34 x 31 mm there is nowhere to put one — so exact counts come from
    ``output_dimension_bins.csv``; read the panel for the pattern (Annotation outputs one value,
    Representation spreads across three decades, Sampling sits at 10²-10³).

    ``self.bins`` holds the ``{task: {decade: count}}`` cross-tab for the caller to write out.

    Parameters
    ----------
    df     : the (Status == "Ready") metadata DataFrame.
    column : the metric column to bin (``"Output Dimension"``).
    name   : output file stem.
    xlabel : metric-axis label.
    show_y : ``False`` hides the task tick labels; see :class:`_HorizontalTaskPanel`.
    cells  : footprint on the reference grid as ``(rows, cols)``.
    """

    #: Diameter of the largest circle. The row pitch at this footprint is ~5.9 mm, so 4.6 mm keeps
    #: the biggest bin inside its own row with a visible gap to its neighbours.
    _MAX_DIAMETER_MM = 4.6

    def __init__(self, ax=None, df=None, column="Output Dimension", name="output_dimension",
                 xlabel="Output dimension", show_y=True, cells=SMALL_SQUARE, range_ticks=False,
                 xlabel_as_title=False):
        BasePlot.__init__(self, ax=ax, cells=cells)
        self.name = name
        self.xlabel_as_title = xlabel_as_title
        ax = self.ax

        tasks = [t for t in TASK_COLORS if (df["Task"] == t).any()]
        vals = df[column]
        # Values <= 0 would have no decade; this column has none (all 218 models are >= 1), but the
        # guard keeps the panel honest if a -1 sentinel ever appears, as in the runtime column.
        ok = df[vals > 0]
        self.n_skipped = len(df) - len(ok)
        decades = np.floor(np.log10(ok[column].to_numpy(dtype=float))).astype(int)
        lo, hi = int(decades.min()), int(decades.max())

        self.bins = {}
        counts, xs, ys, colors = [], [], [], []
        for i, task in enumerate(tasks):
            m = (ok["Task"] == task).to_numpy()
            per = {k: int((decades[m] == k).sum()) for k in range(lo, hi + 1)}
            self.bins[task] = per
            for k, c in per.items():
                if not c:
                    continue
                counts.append(c)
                xs.append(10.0 ** (k + 0.5))     # geometric centre of [10^k, 10^(k+1))
                ys.append(i)
                colors.append(TASK_COLORS[task])

        # matplotlib's scatter `s` is an area in points squared, so s proportional to count IS area
        # proportional to count; the largest bin is pinned to _MAX_DIAMETER_MM and the rest follow.
        d_max_pt = self._MAX_DIAMETER_MM / 25.4 * 72.0
        s_max = d_max_pt ** 2
        cmax = max(counts)
        ax.scatter(xs, ys, s=[s_max * c / cmax for c in counts], color=colors,
                   edgecolors="none", zorder=3)

        # Task axis FIRST: it applies the log scale, which installs a LogLocator and would discard
        # any ticks set before it. Then ticks on the decade EDGES, so the circles visibly sit inside
        # the intervals they summarise rather than on the boundaries.
        self._task_axis(tasks, show_y, xlabel, log=True)
        ax.set_xlim(10.0 ** (lo - 0.15), 10.0 ** (hi + 1.15))
        if range_ticks:
            # One tick per bin, at the circles, labelled with the bin's range (1-9, 10-99, ...).
            # The labels are wider than a bin, so they are tilted 45 degrees, ending at the tick.
            ax.set_xticks([10.0 ** (k + 0.5) for k in range(lo, hi + 1)])
            ax.set_xticklabels([_decade_range_label(k) for k in range(lo, hi + 1)],
                               rotation=45, ha="right", rotation_mode="anchor")
            ax.xaxis.set_minor_locator(matplotlib.ticker.NullLocator())
        else:
            ax.set_xticks([10.0 ** k for k in range(lo, hi + 2)])


def _donut(ax, labels, values, colors, *, ring=0.42, center_value=None, hatches=None):
    """House-style donut: ring clockwise from 12 o'clock, **no labels on the wedges**.

    Labels never go on the wedges because there is nowhere to put them. At the width this is used
    for (30 mm, one cell) labelling around the ring is not merely tight but geometrically impossible:
    ``"Non-commercial 4 (2%)"`` is 20.07 mm of text and even the name alone is 13.46 mm, so labels on
    two sides would consume ~27 mm of the 30 mm before the circle got any. The caller therefore supplies
    a legend beneath, which is also what rescues the 4-of-218 wedge — at 6.6 degrees it can carry no
    label of its own however much room the panel has.

    The hole is not decoration: it holds the **total**, which a pie has nowhere to put, so the panel
    states its own n instead of leaving it to the caption. Returns the wedge list.
    """
    values = np.asarray(values, dtype=float)
    wedges, _ = ax.pie(
        values, radius=1.0, startangle=90, counterclock=False, colors=colors,
        wedgeprops=dict(width=ring, edgecolor="white", linewidth=0.6))
    if hatches:
        # matplotlib draws a hatch in the patch's EDGE colour, which is already white here, so a
        # patterned wedge reads as white-on-hue and still registers as its colour at a glance.
        for w, h in zip(wedges, hatches):
            if h:
                w.set_hatch(h)
    ax.set_aspect("equal")
    # ``ax.pie`` always sets the limits to +/-1.25 to leave room for the outside labels it normally
    # draws. With no such labels that is 20 % of dead margin on every side, which both shrinks the ring
    # and opens a ~3.5 mm gap above a legend anchored below the axes. Pull them in to hug the circle.
    ax.set_xlim(-1.02, 1.02)
    ax.set_ylim(-1.02, 1.02)
    if center_value is not None:
        # The bare total, centred. No unit word beneath it: at this ring size a second line crowds the
        # hole, and every legend row underneath already says what is being counted.
        ax.text(0, 0, f"{int(center_value):,}", ha="center", va="center",
                fontsize=stylia.FONTSIZE_SMALL + 2)
    return wedges


class DonutPlot(BasePlot):
    """A composition as a ring with its key beneath — the shared base for Figure 1's four donuts.

    One implementation for `biomedical_area_donut`, `publication_type_donut`, `license_class_donut`
    and `docker_architecture`, so the four read as a set: same ring, same legend treatment, same total
    in the hole. A subclass only prepares ``(labels, values, colors)``.

    **Why a legend rather than labels around the ring.** At 25 mm, labelling around the circle is
    geometrically impossible rather than merely tight: ``"Non-commercial 1 (<1%)"`` is 20.07 mm of text
    and the name alone is 13.46 mm, so labels on two sides would take more than the whole panel before
    the ring got any. The legend sits beneath at one entry per row, carrying name, count and share, so
    every number is in type rather than estimated off a wedge — which is also the only way a 1.7 degree
    wedge gets named at all.

    **The hole carries the total**, the one thing a pie has nowhere to put, so each panel states its
    own n instead of delegating it to the caption.

    Parameters
    ----------
    labels  : category names, in draw order (clockwise from 12 o'clock).
    values  : counts, same order. The legend shows count and share; the hole shows the sum.
    colors  : one colour per wedge.
    name    : output file stem.
    hatches : optional list of matplotlib hatch strings, one per wedge, for a panel that distinguishes
              categories by **pattern** instead of by hue (see :class:`BiomedicalAreaDonutPlot`). The
              legend swatches carry the same patterns.
    """

    def __init__(self, labels, values, colors, *, name, hatches=None, total=None,
                 ax=None, cells=None):
        values = np.asarray(values, dtype=float)
        BasePlot.__init__(self, ax=ax, cells=cells or _donut_cells(len(labels)))
        self.name = name
        self.counts = {l: int(v) for l, v in zip(labels, values)}
        # ``total`` overrides the wedge sum, for a field where a model could belong to more than one
        # wedge: pass the distinct model count, so the hole never states a count that does not exist.
        self.total = int(values.sum() if total is None else total)
        if ax is None:
            self._place_ring_axes()
        _donut(self.ax, labels, values, colors, center_value=self.total, hatches=hatches)
        # Legend rows are in wedge order, so scanning the key top-to-bottom walks the ring clockwise
        # from 12 o'clock, and they carry the count — the number the ring cannot show.
        #
        # NO percentage here, and that is what forces the panel size: the legend must
        # stay narrower than the ring or tight_layout shrinks the axes to fit it and the ring collapses,
        # and at 25 mm "AMD64 + ARM64 129 (62%)" is 25.94 mm against a ~20 mm budget. Dropping it costs
        # little — the share is exactly what the ring already encodes, and the hole gives the total to
        # divide by, so the panel would have been saying the same thing three ways.
        rows = [f"{l} {int(v)}" for l, v in zip(labels, values)]
        # Handle spacing is tighter than the repo default: the legend has to stay narrower than the
        # ring (see _place_ring_axes), and at 25 mm the architecture key had no room to spare.
        self.legend({r: c for r, c in zip(rows, colors)},
                    hatches=({r: h for r, h in zip(rows, hatches)} if hatches else None),
                    ncol=1, loc="upper center", bbox_to_anchor=(0.5, -0.02),
                    handlelength=0.9, handletextpad=0.4, labelspacing=0.35,
                    borderpad=0.1)
        # A pie axis has no x or y, but stylia's preset leaves "X-axis / Units" placeholders on any
        # axis whose labels are never set — so this call is what clears them, not decoration.
        self.label(xlabel="", ylabel="")

    def save(self, output_dir):
        with matplotlib.rc_context({"savefig.pad_inches": _TIGHT_PAD_IN}):
            super().save(output_dir)

    def _place_ring_axes(self):
        """Swap the stylia axes for a square one at a fixed position at the top of the figure.

        With the default subplot, ``tight_layout`` shrinks the axes to fit a legend wider than it, so
        the ring's size and height followed the length of the longest label and the donuts did not
        line up. An ``add_axes`` axes is left alone by ``tight_layout``: every ring is
        ``DONUT_RING_MM`` across and the same distance below the top of its panel, so panels placed
        with their tops aligned have their rings aligned.
        """
        width_mm, height_mm = (v * 25.4 for v in self.fig.get_size_inches())
        side = DONUT_RING_MM * 1.02          # _donut sets the limits to +/-1.02 for a radius-1 ring
        self.fig.delaxes(self.ax)
        self.ax = self.fig.add_axes([(width_mm - side) / 2 / width_mm, 1 - side / height_mm,
                                     side / width_mm, side / height_mm])


class LicenseClassDonutPlot(DonutPlot):
    """Licence composition as a **donut** — the compositional counterpart to the ``license`` bar panel.

    Slices are the four **reuse classes**, not the twelve individual licences. That is a deliberate
    limit, not a shortcut: five of the twelve licences cover exactly one model each, which on 218
    models is a **1.7 degree wedge** — invisible, unlabellable, and impossible to tell apart from the
    other four. The per-licence detail is what the bar panel is for; a circle can only carry the
    four-way split. Even here Non-commercial is 4 models (6.6 degrees), a sliver that exists on the
    ring only to be accounted for — it is the legend that actually tells a reader it is there.

    Ordered by count, so the smallest wedge finishes at the 12 o'clock start line rather than being
    buried between two large ones, where it would read as a rendering artefact.

    Parameters
    ----------
    counts : the grouped licence DataFrame (``value``, ``count``, ``class``) from the script.
    """

    def __init__(self, ax=None, counts=None, cells=None):
        by_class = counts.groupby("class")["count"].sum()
        # The reindex below silently drops any class with no LICENSE_CLASS_COLORS entry, which would
        # take its models out of the donut without touching the total in the hole. Counterpart to the
        # unmapped-licence guard in 01_ersilia_metadata.py: a new reuse class needs a colour here.
        _uncoloured = sorted(set(by_class.index) - set(LICENSE_CLASS_COLORS))
        if _uncoloured:
            raise KeyError(f"Licence reuse classes with no LICENSE_CLASS_COLORS entry: {_uncoloured}")
        by_class = (by_class.reindex(list(LICENSE_CLASS_COLORS))
                    .dropna()
                    .sort_values(ascending=False))
        DonutPlot.__init__(self, list(by_class.index), by_class.to_numpy(dtype=float),
                           [LICENSE_CLASS_COLORS[k] for k in by_class.index],
                           name="license_class_donut", ax=ax, cells=cells)


class ArchitectureDonutPlot(DonutPlot):
    """Share of models whose container is also built for ARM64, as a donut.

    The underlying field only ever holds ``AMD64`` or ``AMD64,ARM64`` — there is **no ARM-only build**
    — so this is "also built for ARM" versus "x86 only", not a three-way split.

    This is a **snapshot, not a trend**: dual-arch is 45 % among models incorporated in 2021 and 77 %
    among 2026 ones, so the headline share is accumulated stock rather than current build practice, and
    the incorporation-date range of the source metadata belongs in any caption.

    Colours are two strengths of purple (see ``ARCH_COLORS``).

    Parameters
    ----------
    df : the (Status == "Ready") metadata DataFrame.
    """

    def __init__(self, ax=None, df=None, cells=None):
        counts = (df["Docker Architecture"].map(ARCH_DISPLAY)
                  .value_counts()
                  .reindex(list(ARCH_COLORS))
                  .dropna())
        DonutPlot.__init__(self, list(counts.index), counts.to_numpy(dtype=float),
                           [ARCH_COLORS[k] for k in counts.index],
                           name="docker_architecture", ax=ax, cells=cells)


class BiomedicalAreaDonutPlot(DonutPlot):
    """Biomedical Area groups of the Activity prediction models as a donut, in orange tones.

    The three groups (Antibacterial, ADMET, Other) and the rule for a model in more than one group
    live in ``BIOAREA_GROUP`` / ``BIOAREA_GROUP_PRIORITY`` (default.py); the script does the counting.

    Parameters
    ----------
    counts : the grouped Biomedical Area DataFrame (``value``, ``count``) from the script, with the
             number of models in ``counts.attrs["n_models"]``.
    """

    def __init__(self, ax=None, counts=None, cells=None):
        labels = counts["value"].tolist()
        DonutPlot.__init__(self, labels, counts["count"].to_numpy(dtype=float),
                           [BIOAREA_GROUP_COLORS[l] for l in labels],
                           total=counts.attrs.get("n_models"),
                           name="biomedical_area_donut", ax=ax, cells=cells)


class PublicationTypeDonutPlot(DonutPlot):
    """Publication Type (peer reviewed, preprint, other) of every model, as a donut.

    Parameters
    ----------
    counts : the Publication Type counts DataFrame (``value``, ``count``) from the script.
    """

    def __init__(self, ax=None, counts=None, cells=None):
        by_type = counts.set_index("value")["count"]
        unknown = sorted(set(by_type.index) - set(PUBLICATION_TYPE_ORDER))
        if unknown:
            raise KeyError(f"Publication types with no PUBLICATION_TYPE_COLORS entry: {unknown}")
        labels = [t for t in PUBLICATION_TYPE_ORDER if t in by_type.index]
        DonutPlot.__init__(self, labels, by_type[labels].to_numpy(dtype=float),
                           [PUBLICATION_TYPE_COLORS[t] for t in labels],
                           name="publication_type_donut", ax=ax, cells=cells)


class TaskSubtaskWafflePlot(BasePlot):
    """One square per model, coloured by subtask (Figure 1 b).

    Squares are laid out in reading order through the subtasks (which are already grouped by parent
    task), so each subtask is a contiguous run and each task a contiguous band of one hue. The hub total
    is *shown* rather than stated: every model is one mark, and the six subtasks are compared as areas
    of a whole. What it costs is precision — reading 52 vs 39 off a waffle means counting.

    The panel carries its **own legend**, which is also the subtask colour key for the bar panels
    beside it (c, d). Legend labels carry each subtask's count, which is exactly what the waffle itself
    conveys badly, and are abbreviated (``_LEGEND_ABBREV``) so the two-column key stays narrower than
    the grid: the grid, not the legend, then sets the panel width.

    ``self.blank`` records how many trailing cells of the grid went unfilled, so a caller can flag a
    ragged last row (244 models on a 16-wide grid leave 12).

    Parameters
    ----------
    sub   : subtask counts DataFrame with columns ``value`` (short display label) and ``count``,
            already ordered by parent task then count within task.
    cols  : squares per row (``FIG1_WAFFLE_COLS``).
    cells : footprint on the reference grid as ``(rows, cols)``.
    legend_ncol : columns of the legend beneath the grid.
    """

    #: Legend-only abbreviations of the subtask display labels, so the two-column key fits under the
    #: grid. Deliberately NOT folded into ``SUBTASK_DISPLAY``.
    _LEGEND_ABBREV = {
        "Activity prediction": "Activity pred.",
        "Property prediction": "Property pred.",
        "Similarity search": "Similarity",
    }

    _PAD = 0.16       # white gap between squares, in square-widths

    def __init__(self, ax=None, sub=None, cols=FIG1_WAFFLE_COLS,
                 cells=((FIG1_WAFFLE_HEIGHT_MM - _SAVE_PAD_MM) / CELL_MM,
                        (FIG1_WAFFLE_WIDTH_MM - _PLACED_AXES_PAD_MM) / CELL_MM),
                 name="task_subtask_waffle", legend_ncol=FIG1_WAFFLE_LEGEND_COLS):
        BasePlot.__init__(self, ax=ax, cells=cells)
        self.name = name
        ax = self.ax

        units = []
        for v, c in zip(sub["value"], sub["count"]):
            units.extend([v] * int(c))
        rows = math.ceil(len(units) / cols)
        self.blank = rows * cols - len(units)

        # Grid axes placed by hand at the full figure width. With the default subplot, the square
        # aspect and tight_layout settled differently on each save, so the PNG and the PDF of this
        # panel came out several mm apart.
        if self.fig.axes == [ax]:
            fig_w, fig_h = (v * 25.4 for v in self.fig.get_size_inches())
            grid_h = fig_w * (rows + 0.3) / (cols + 0.3)      # same margins as the limits below
            self.fig.delaxes(ax)
            ax = self.ax = self.fig.add_axes([0, 1 - grid_h / fig_h, 1, grid_h / fig_h])

        for i, v in enumerate(units):
            r, c = divmod(i, cols)
            ax.add_patch(mpatches.Rectangle(
                (c + self._PAD / 2, -r + self._PAD / 2), 1 - self._PAD, 1 - self._PAD,
                facecolor=SUBTASK_COLORS[v], edgecolor="none"))

        ax.set_xlim(-0.15, cols + 0.15)
        ax.set_ylim(-(rows - 1) - 0.15, 1.15)
        ax.set_aspect("equal")
        ax.set_axis_off()

        # Keyed in fill order (grouped by parent task), not palette order, so scanning the legend
        # top-to-bottom walks the waffle top-to-bottom. Two columns, on abbreviated labels: three
        # columns would overrun even the 60 mm panel, and at quarter width the unabbreviated two
        # columns already do (48.3 mm of key against a 45.0 mm panel). Spacing is tightened from the
        # matplotlib defaults on purpose: the legend band is the only thing adding height below a
        # landscape grid, so its height is what tunes the panel's aspect.
        # Left-aligned (``loc="upper left"`` anchored at x=0), not centred: the two columns hold labels
        # of different lengths, so centring the block leaves its left edge floating away from the
        # grid's own left edge above it. Aligning both to x=0 lets the key read as part of the panel.
        self.legend({f"{self._LEGEND_ABBREV.get(v, v)} ({int(c)})": SUBTASK_COLORS[v]
                     for v, c in zip(sub["value"], sub["count"])},
                    ncol=legend_ncol, loc="upper left", bbox_to_anchor=(0.0, 0.0),
                    handlelength=1.1, handletextpad=0.5, labelspacing=0.35,
                    columnspacing=1.0, borderpad=0.1)
        self.label(title="Tasks & subtasks")


# --------------------------------------------------------------------------------------
# Sizing for the two stacked subtask panels (see _stack_cells and save_metadata_figures)
# --------------------------------------------------------------------------------------
#: The two cross-tab fields drawn as one vertical unit, TOP FIRST. Output (4 bars) goes above
#: Source Type (3 bars), and the order is what decides which panel drops its axis title: only the
#: upper one does, so the unit reads "Number of models" once, under the whole block, where a reader
#: expects the shared unit of a stacked pair to be. Any cross-tab field NOT listed here gets a
#: default footprint and its own axis instead of being sized into the unit.
_SUBTASK_STACK_ORDER = ("Output", "Source Type")

#: HEIGHT band of a StackedFieldBarPlot, per ``show_xlabel``: figure height minus AXES height, in mm.
#: Everything ``tight_layout`` spends on x tick labels and the optional axis title.
#:
#: MEASURED with ``tools/probe_stack_geometry.py`` and **constant to four decimals** over 19-23 mm and
#: over both fields — which is the whole reason the solver works in axes height. Re-run the probe if
#: the font sizes or the axis labels change. Dropping the axis title is worth 3.40 mm of it.
_AXES_BAND_MM = {True: 11.6634, False: 8.2659}

#: Saved page size minus FIGURE size, in mm — savefig's tight-bbox pad, measured with the same probe.
#: Height is the same either way. Width differs by 0.03 mm between the two panels because
#: ``tight_layout`` sizes each one's y tick-label column to its own content; the value here is the
#: WIDER panel's, so sizing on it keeps NEITHER over the width budget.
_PAGE_PAD_MM = 1.271
_PAGE_PAD_W_MM = 1.247

#: One canvas pixel, in mm — the finest size difference the layout can express (see ``_LAYOUT_DPI``).
#: The figure size is the requested footprint rounded to the NEAREST pixel, not floored, so a panel can
#: come out up to HALF a pixel bigger than asked for. Since the budget is a ceiling, every solved size
#: is backed off by that half pixel: without it the width lands 0.02 mm over, which is nothing on the
#: page but does mean the panel no longer honours a number someone else's layout is built on.
_PIXEL_MM = 25.4 / _LAYOUT_DPI

#: TARGET CROP size of the stacked subtask unit, in mm — the space the pair occupies on the page,
#: which is what a layout budget is actually about. Width is per panel; height is the two panels
#: TOGETHER (Figure 1 c and d).
#:
#: NOTE these are saved-page sizes, not ``cells`` footprints. The tick labels and the axis title are
#: drawn outside the figure canvas, so ``bbox_inches="tight"`` writes a page LARGER than the
#: footprint — by ~1.27 mm in each direction here. ``_stack_cells`` works backwards from these targets
#: to the footprints, and the script re-reads the saved PDFs' own ``/MediaBox`` afterwards
#: (``plotting_base.pdf_page_mm``) and flags any overrun.
_SUBTASK_STACK_WIDTH_MM = FIG1_STACK_WIDTH_MM     # saved page width of EACH panel
_SUBTASK_STACK_HEIGHT_MM = FIG1_STACK_HEIGHT_MM   # saved page heights of the two panels SUMMED

#: Bar geometry inside a StackedFieldBarPlot, needed to solve for equal bar thickness across two
#: panels with different bar counts. ``stacked_hbar`` leaves the y axis autoscaled, so the view
#: spans the bars' own extent — ``n - 1`` between the first and last centre plus half a bar
#: overhanging at each end — inflated by matplotlib's 5% margin top and bottom. Thickness is
#: therefore ``0.8 x axes_height / _y_span(n)``, NOT ``0.8 x axes_height / n``: at 3 bars the overhang
#: and the margins are worth 10% of the axes, and using the bar count instead leaves the two panels'
#: bars 3% apart — a small error, but in the one quantity this pair is being sized to equalise.
_BAR_HEIGHT_DATA = 0.8        # matplotlib's barh default, which stacked_hbar does not override
_Y_MARGIN = 0.05              # rcParams["axes.ymargin"]; stylia leaves it at the matplotlib default


def _y_span(n_bars):
    """A StackedFieldBarPlot's y view height in DATA units, for ``n_bars`` bars."""
    return (n_bars - 1 + _BAR_HEIGHT_DATA) * (1 + 2 * _Y_MARGIN)


def _stack_axes_heights(n_top, n_bot, height_mm=_SUBTASK_STACK_HEIGHT_MM):
    """Axes heights in mm for the two stacked subtask panels, as ``(top, bottom)``.

    The whole sizing problem, solved in the one quantity that behaves. Page height is figure height
    plus a constant pad, and figure height is axes height plus a constant band, so the height budget
    buys ``_SUBTASK_STACK_HEIGHT_MM`` minus two pads and two bands of axes — and that is what gets
    divided between the panels.

    It is divided in the ratio of their **y spans**, because drawn bar thickness is
    ``_BAR_HEIGHT_DATA x axes_height / _y_span(n)`` — so equal thickness means equal
    ``axes_height / _y_span(n)``, nothing more. Note the split is by span, NOT by bar count: the
    half-bar overhang and the 5% margins make a 3-bar panel's span 2.8 units rather than 3, and
    ignoring that is a 3% error in the very thing being equalised.

    Only the LOWER panel carries the axis title, so it spends 3.40 mm more of its figure on the band;
    the two footprints therefore come out nearly equal even though the *axes* split is 4:3.
    """
    spans = (_y_span(n_top), _y_span(n_bot))
    axes_total = (height_mm - 2 * _PAGE_PAD_MM - _PIXEL_MM
                  - _AXES_BAND_MM[False] - _AXES_BAND_MM[True])
    return tuple(axes_total * s / sum(spans) for s in spans)


def _stack_cells(n_top, n_bot, width_mm=_SUBTASK_STACK_WIDTH_MM,
                 height_mm=_SUBTASK_STACK_HEIGHT_MM):
    """Footprints for the two stacked subtask panels, as ``((rows, cols), (rows, cols))``.

    The solved axes heights (:func:`_stack_axes_heights`) plus each panel's own band give the figure
    height, which is what ``cells`` expresses — so the footprint is not a fudge factor here, it is the
    figure. Width is the page budget less the wider panel's measured pad, the same value for both so
    their axes frames stay registered.

    Returns fractional cells — the documented off-grid exception, unavoidable here since the sizes
    are physical millimetres rather than grid multiples.
    """
    cols = (width_mm - _PAGE_PAD_W_MM - _PIXEL_MM / 2) / CELL_MM
    return tuple(((axes_mm + _AXES_BAND_MM[show_xlabel]) / CELL_MM, cols)
                 for axes_mm, show_xlabel in zip(_stack_axes_heights(n_top, n_bot, height_mm),
                                                 (False, True)))


# Measured WIDTH furniture for a horizontal TaskMetricBoxPlot (mm), the counterpart of the height
# constants above: the task tick-label column costs 14.2 mm, and it is fixed in points, so it does not
# scale with the footprint. Verified linear to within 0.5 mm over declared widths of 33-54 mm.
_BOX_FURN_Y_MM = 19.43            # with task tick labels (show_y=True)
_BOX_FURN_NO_Y_MM = 5.24          # without (show_y=False)
# Crop pad differs between the two: the labelled panel's tick-label column sits slightly outside what
# tight_layout reserves for it, so its tight bbox runs ~1.4 mm wider than a bare panel's.
_BOX_CROP_PAD_Y_MM = 2.57
_BOX_CROP_PAD_MM = 1.15


def _box_row_cells(total_mm, n_panels, height_cells):
    """Footprints for a row of ``n_panels`` horizontal box panels sharing one category axis.

    Sized so the panels' tight crops **sum to** ``total_mm`` and every panel gets the **same drawn
    axes width**, which is the point of the exercise: the leftmost panel has to be wider than the
    others by exactly its tick-label column, or the three metric axes come out different lengths and
    the row reads as though the metrics had been scaled differently.

    Returns ``(footprints, axes_width_mm)``. The second value is what the caller checks its axis
    labels against — an xlabel wider than the axes overhangs it and *sets* the crop width, silently
    blowing the row's budget (the runtime label is 26.2 mm against a 28.9 mm axes, the tightest of
    the three).
    """
    furniture = (_BOX_FURN_Y_MM + _BOX_CROP_PAD_Y_MM
                 + (n_panels - 1) * (_BOX_FURN_NO_Y_MM + _BOX_CROP_PAD_MM))
    axes_w = (total_mm - furniture) / n_panels
    first = (axes_w + _BOX_FURN_Y_MM) / CELL_MM
    rest = (axes_w + _BOX_FURN_NO_Y_MM) / CELL_MM
    return ([(height_cells, first)]
            + [(height_cells, rest)] * (n_panels - 1)), axes_w


def save_metadata_figures(counts, df, output_dir, cross_tabs):
    """Render every Figure 1 metadata panel as its own figure and save each one.

    Each panel is built standalone (``ax=None``), so it sizes itself from its ``cells`` footprint
    (3 cm square grid; see ``plotting_base``) and is written as both a raster PNG
    (``output_dir/png/<name>.png``) and a vector PDF (``output_dir/pdf/<name>.pdf``) ready for
    Illustrator. Panel footprints are also recorded in ``output_dir/figure_cells.json``. Panels carry
    no letters: ``tools/assemble_figure1.py`` lays them out with letters as a preview, and the
    publication figure is assembled in Illustrator.

    Parameters
    ----------
    counts     : dict field -> counts DataFrame. ``counts["Subtask"]`` must be ordered by parent task;
                 ``counts["Biomedical Area grouped"]`` carries ``attrs["n_models"]``.
    df         : the (Status == "Ready") metadata DataFrame.
    output_dir : directory to write ``png/``, ``pdf/`` and ``figure_cells.json`` into.
    cross_tabs : dict ``field -> wide count DataFrame`` of that field crossed with Subtask (index =
                 field values in draw order, columns = subtasks in stacking order), for the two fields
                 in ``_SUBTASK_STACK_ORDER``.
    """
    # e: the four donuts, in their left-to-right order.
    plots = [
        BiomedicalAreaDonutPlot(counts=counts["Biomedical Area grouped"]),
        PublicationTypeDonutPlot(counts=counts["Publication Type"]),
        LicenseClassDonutPlot(counts=counts["License grouped"]),
        ArchitectureDonutPlot(df=df),
    ]

    # f: three HORIZONTAL panels sharing one task axis. Only the first draws the task tick labels, so
    # it is wider than the other two by exactly its label column and all three metric axes come out
    # the same length; the metric names are titles above the plots. Names and labels derive from
    # RUNTIME_BATCH so they cannot drift from the column plotted. The -1 sentinels are skipped, never
    # imputed, and any task left with nothing keeps a "not measured" slot (the class reports coverage,
    # which is printed). The third panel is decade-binned circles rather than a box: Output Dimension
    # is heavily tied, so a swarm would overplot onto a few x positions.
    box_row = [
        (TaskMetricBoxPlot, RUNTIME_COLUMN, f"runtime_{RUNTIME_BATCH}",
         f"Runtime, {RUNTIME_BATCH:,} molecules (s)"),
        (TaskMetricBoxPlot, "Image Size", "image_size", "Docker image size (MB)"),
        (TaskOutputDimensionCirclesPlot, "Output Dimension", "output_dimension",
         "Output dimension"),
    ]
    box_cells, _ = _box_row_cells(
        FIG1_TECH_ROW_WIDTH_MM + len(box_row) * _TIGHT_PAD_LOSS_MM, len(box_row),
        height_cells=(FIG1_BOTTOM_ROW_HEIGHT_MM - _SAVE_PAD_MM + _TIGHT_PAD_LOSS_MM) / CELL_MM)
    for (cls, column, name, xlabel), cells in zip(box_row, box_cells):
        extra = {"xlabel_as_title": True}
        if cls is TaskOutputDimensionCirclesPlot:
            # Tilted range labels are deeper than plain tick labels: extra figure height, so that
            # its axes stay as tall as those of the other two panels.
            extra["range_ticks"] = True
            cells = (cells[0] + FIG1_RANGE_TICKS_EXTRA_MM / CELL_MM, cells[1])
        plots.append(cls(df=df, column=column, name=name,
                         xlabel=FIG1_TECH_LABELS.get(name, xlabel),
                         show_y=name == box_row[0][2], cells=cells, **extra))

    # b: the subtask waffle, which is also the colour key for c and d.
    plots.append(TaskSubtaskWafflePlot(sub=counts["Subtask"]))

    # c and d: one bar per field value, segmented by subtask, stacked as one unit (c over d) with
    # bars of equal thickness; only d carries the axis title. 5% headroom past the longest bar, which
    # otherwise ends exactly on the right spine.
    stack = list(_SUBTASK_STACK_ORDER)
    stack_cells = _stack_cells(len(cross_tabs[stack[0]]), len(cross_tabs[stack[1]]))
    for field, cells, show_xlabel in zip(stack, stack_cells, (False, True)):
        plots.append(StackedFieldBarPlot(
            table=cross_tabs[field], colors=SUBTASK_COLORS, legend_kw=None, cells=cells,
            show_xlabel=show_xlabel,
            xlim=(0, cross_tabs[field].sum(axis=1).max() * 1.05),
            name=f"{field.lower().replace(' ', '_')}_by_subtask"))

    footprints = {}
    for p in plots:
        if isinstance(p, _HorizontalTaskPanel):
            p.measure_fit()          # must happen before save() closes the figure
        p.save(output_dir)
        footprints[p.name] = list(p.cells)
        if isinstance(p, TaskSubtaskWafflePlot):
            print(f"\n[{p.name}] unfilled trailing cells in the last row: {p.blank}")
        if isinstance(p, TaskMetricBoxPlot):
            gaps = {t: c for t, c in p.coverage.items() if c[0] < c[1]}
            print(f"\n[{p.name}] measured per task: "
                  + ", ".join(f"{t} {n}/{tot}" for t, (n, tot) in p.coverage.items()))
            if gaps:
                print(f"{'':{len(p.name) + 3}}unmeasured models skipped (Airtable -1 sentinel), "
                      f"NOT imputed: " + ", ".join(f"{t} {tot - n}" for t, (n, tot) in gaps.items()))
        if isinstance(p, TaskOutputDimensionCirclesPlot):
            print(f"\n[{p.name}] decade bins per task (area-proportional circles): "
                  + "; ".join(f"{t} " + " ".join(f"1e{k}:{c}" for k, c in b.items() if c)
                              for t, b in p.bins.items()))
            if p.n_skipped:
                print(f"{'':{len(p.name) + 3}}{p.n_skipped} non-positive values skipped "
                      f"(no decade), NOT imputed")
        if isinstance(p, _HorizontalTaskPanel):
            fits = p.xlabel_mm <= p.axes_mm
            print(f"{'':{len(p.name) + 3}}axes {p.axes_mm:.2f} mm wide vs xlabel {p.xlabel_mm:.2f} mm"
                  + ("" if fits else "  <-- xlabel OVERHANGS: it now sets the crop width, so the "
                                     "box row no longer sums to its budget. Shorten it."))
        if isinstance(p, ArchitectureDonutPlot):
            print(f"{'':{len(p.name) + 3}}{p.counts} — snapshot, not a trend "
                  f"(45% dual-arch among 2021 models vs 77% among 2026)")

    with open(os.path.join(output_dir, "figure_cells.json"), "w") as f:
        json.dump(footprints, f, indent=2)
