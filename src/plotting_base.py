"""Base plotting module: stylia presets + the BasePlot contract.

This mirrors the plotting architecture of the ``zairachem-docker`` repo
(``zairachem/report/__init__.py``): the publication presets are applied **once at
import time**, and every concrete plot subclasses :class:`BasePlot`.

The key contract is the ``ax`` argument. A plot either

- self-builds a standalone single-panel figure (``ax=None``), or
- draws into an axis handed to it by a figure builder (``ax=<existing axis>``).

The second mode is what lets a builder compose many plots into one condensed
multi-panel figure while each plot class stays reusable on its own.

Semantic colours live in :mod:`plotting_colors`; concrete plots live in the
per-analysis modules (e.g. :mod:`plots_metadata`).
"""

import math
import os

import matplotlib
import stylia

from plotting_utils import ref_line as _ref_line
from plotting_utils import sentence_case as _sentence_case
from plotting_utils import swatch_legend as _swatch_legend

# Publication-ready presets, applied once when this module is imported. Any script
# that imports the plotting stack gets the same style without repeating the calls.
stylia.set_format("print")
stylia.set_style("article")

# Hatch strokes: matplotlib's default 1.0 pt is the same weight as a bar's own outline, which at this
# figure scale turns a patterned fill into coarse stripes that read as damage rather than as texture.
# 0.35 keeps a pattern legible while leaving the wedge's colour the thing you see first. Set here with
# the other presets so every hatched artist in the repo agrees.
matplotlib.rcParams["hatch.linewidth"] = 0.35

# Legends use stylia's print default (legend.fontsize, 6 pt) in every figure: no legend sets its own
# size (user rule, 2026-12-05). stylia leaves legend titles at font.size (5 pt), so they are tied to
# the same value here.
matplotlib.rcParams["legend.title_fontsize"] = matplotlib.rcParams["legend.fontsize"]

# House style: axis labels read as sentences — "Own-assay AUROC", not "own-assay AUROC". Enforced by
# wrapping ``stylia.label`` ONCE, here, rather than by capitalising the ~30 label literals spread over
# the plots_* modules. This is an invariant, and an invariant needs a single enforcement point: with
# the literals fixed by hand the next label anyone adds quietly breaks the rule, and nothing catches
# it. Every module sets axis text through ``stylia.label`` / ``st.label`` — the same module object, so
# one wrap covers them all, existing and future.
#
# Only x/y labels are transformed. Titles are not: ``BasePlot.label`` does not render them at all (per
# the figure conventions, titles and panel letters are added in Illustrator), and the small-multiple
# cell identifiers that DO reach ``set_title`` are genus abbreviations whose case is already correct.
#
# The few panels that bypass stylia and call ``ax.set_xlabel`` directly apply ``sentence_case``
# themselves — grep for it if you add another.
if not getattr(stylia.label, "_sentence_cased", False):
    _stylia_label = stylia.label

    def _label_sentence_case(ax, xlabel=None, ylabel=None, title=None, abc=None):
        return _stylia_label(ax, xlabel=_sentence_case(xlabel), ylabel=_sentence_case(ylabel),
                             title=title, abc=abc)

    _label_sentence_case._sentence_cased = True
    stylia.label = _label_sentence_case

# Reference grid for Nature-style figure footprints. stylia's "print" format is
# SIZE = 7.09" = 180 mm (Nature two-column width), and create_figure's width/height are
# fractions of SIZE. Splitting that width into 6 cells gives true 3 cm square cells, so a
# panel with cells=(rows, cols) renders at (cols/6 x 180 mm) wide by (rows/6 x 180 mm) tall.
# A full page (180 x 215 mm) is therefore 6 cells wide by ~7.2 cells tall.
CELLS_PER_WIDTH = 6
CELL_CM = 3.0

#: Millimetres per reference cell, for panels that have to reason in physical units.
CELL_MM = CELL_CM * 10.0


def crop_size_mm(fig):
    """Physical size in mm of the page ``save`` will actually write for ``fig``.

    ``stylia.save_figure`` uses ``bbox_inches="tight"``, so the saved page is the figure's
    *content* bbox plus ``savefig.pad_inches`` on every side — not the size requested through
    ``cells``. A panel whose content does not fill its footprint comes out smaller, and one whose
    legend overhangs the axes comes out larger.

    Call this when a panel has to be sized against another panel's real height (see
    ``plots_metadata._stack_cells``) rather than against its nominal footprint. ``tight_layout`` is
    applied first, exactly as ``save_figure`` does, so the measurement matches the file.

    Returns ``(width_mm, height_mm)``. The height is exact; the width can run ~1 mm larger in the
    saved file, so treat it as a close lower bound.
    """
    import matplotlib.pyplot as plt

    plt.figure(fig.number)
    plt.tight_layout()
    fig.canvas.draw()
    bb = fig.get_tightbbox(fig.canvas.get_renderer())
    pad = 2 * plt.rcParams["savefig.pad_inches"]
    return ((bb.width + pad) * 25.4, (bb.height + pad) * 25.4)


def pdf_page_mm(path):
    """Physical size in mm of a saved PDF's page, read from its ``/MediaBox``.

    The ground truth for a panel sized against a physical budget, and the only one: ``crop_size_mm``
    predicts the height exactly but its **width runs ~1.2 mm under** what ``savefig`` writes, so a
    panel calibrated on it comes out over budget. Use this after ``save`` to check a figure against
    the space it has to fit; use ``crop_size_mm`` only when the size is needed *before* saving (to
    size a second panel against this one).

    Returns ``(width_mm, height_mm)``.
    """
    import re

    with open(path, "rb") as f:
        m = re.search(rb"/MediaBox\s*\[\s*([\d.]+)\s+([\d.]+)\s+([\d.]+)\s+([\d.]+)", f.read())
    if m is None:
        raise ValueError(f"no /MediaBox in {path}")
    x0, y0, x1, y1 = (float(v) for v in m.groups())
    return ((x1 - x0) * 25.4 / 72, (y1 - y0) * 25.4 / 72)


class BasePlot:
    """Base class for a single plot panel.

    Parameters
    ----------
    ax : matplotlib Axes or None
        If ``None``, a standalone one-panel figure is created via
        ``stylia.create_figure``, sized from ``cells`` (see below), and its axis is used.
        Otherwise the given axis is drawn into (used when a builder composes a multi-panel
        figure) and ``cells`` does not affect sizing.
    cells : tuple(int, int)
        Footprint on the reference grid as ``(rows, cols)`` in 3 cm square cells. Drives the
        standalone figure size: ``width = cols / CELLS_PER_WIDTH``, ``height = rows /
        CELLS_PER_WIDTH`` (fractions of stylia's print width).
    """

    def __init__(self, ax=None, cells=(2, 2), **kwargs):
        self.cells = cells
        self.name = "base"
        self.is_available = True
        if ax is None:
            rows, cols = cells
            fig, axs = stylia.create_figure(
                1, 1, width=cols / CELLS_PER_WIDTH, height=rows / CELLS_PER_WIDTH
            )
            self.ax = axs.next()
            self.fig = fig
        else:
            self.ax = ax
            self.fig = ax.figure

    # -- shared chrome helpers (house style flows through these) -------------
    def label(self, xlabel="", ylabel="", title=""):
        """Label this panel's axis via stylia (the one place panels set axis text).

        ``title`` is accepted for call-site compatibility but intentionally NOT rendered: per the
        figure conventions a standalone panel carries no title (titles and lettering are added in
        Illustrator). Small-multiple cell identifiers go through ``stylia.label`` / ``roc_panel``
        directly and are unaffected.
        """
        stylia.label(self.ax, xlabel=xlabel, ylabel=ylabel)

    def ref_line(self, value, axis="x", **kw):
        """Dashed neutral reference line on this panel's axis."""
        return _ref_line(self.ax, value, axis=axis, **kw)

    def legend(self, mapping, **kw):
        """Frameless swatch legend on this panel's axis from a ``{label: colour}`` mapping."""
        return _swatch_legend(self.ax, mapping, **kw)

    def _unavailable(self):
        """Mark the panel as having no data to draw (``save`` becomes a no-op)."""
        self.is_available = False

    #: Exact plot-frame size ``(width_mm, height_mm)``, or ``None`` for the usual tight crop. When
    #: set, ``save`` builds the page around a frame of exactly this size (see ``_fix_frame``).
    frame_mm = None

    #: ``True`` when the plot has laid out its own page at an exact size (axes placed by hand, layout
    #: engine off): ``save`` then writes the figure as it is, with no tight crop and no padding.
    fixed_page = False
    #: ``True`` to save a fixed page with a transparent background (PNG alpha, no PDF page fill); only
    #: read on the ``fixed_page`` path.
    transparent = False

    def _fix_frame(self):
        """Resize the figure so ``self.ax`` is exactly ``frame_mm`` and the page just holds the rest.

        For panels whose frames must match other panels' exactly: a tight crop only gets the frame
        to within ~0.25 mm, because the crop moves in steps of text extents. The decorations are
        laid out once (``tight_layout``), the layout engine is switched off so nothing moves the
        frame again, and the page grows or shrinks around the frame by the measured decoration
        margins plus ``savefig.pad_inches``. Twin axes sharing the frame move with it. Works with an
        axes divider too: the divider's base box is grown until the carved-out frame hits the target.
        Repeated because a few decorations (an inline axis label, divider tracks sized in percent)
        depend on the frame size.
        Raises if the frame does not come out at the requested size.
        """
        import matplotlib
        import matplotlib.pyplot as plt
        import numpy as np

        plt.figure(self.fig.number)
        if self.fig.get_layout_engine() is not None:
            plt.tight_layout()
        self.fig.set_layout_engine("none")
        width, height = (v / 25.4 for v in self.frame_mm)
        pad = matplotlib.rcParams["savefig.pad_inches"]
        to_in = self.fig.dpi_scale_trans.inverted()
        # The frame is what ``self.ax`` draws, but what can be set is its ORIGINAL position: an axes
        # divider (make_axes_locatable) carves tracks, a summary row and a colourbar out of that box,
        # so the frame is smaller than it. Each pass grows the box by what the frame still lacks; for
        # a plain axes the two are the same box and one pass is exact.
        box_w, box_h = (v * s for v, s in zip(self.ax.get_position(original=True).size,
                                               self.fig.get_size_inches()))
        for _ in range(8):
            self.fig.canvas.draw()
            renderer = self.fig.canvas.get_renderer()
            fig_w0, fig_h0 = self.fig.get_size_inches()
            tight = self.fig.get_tightbbox(renderer)
            frame = self.ax.get_window_extent(renderer).transformed(to_in)
            box = self.ax.get_position(original=True)
            box_x0, box_y0 = box.x0 * fig_w0, box.y0 * fig_h0
            box_w, box_h = box_w + width - frame.width, box_h + height - frame.height
            # Offsets of the frame inside the box, and of the page content around the frame.
            in_left, in_bottom = frame.x0 - box_x0, frame.y0 - box_y0
            left, right = frame.x0 - tight.x0, tight.x1 - frame.x1
            bottom, top = frame.y0 - tight.y0, tight.y1 - frame.y1
            fig_w, fig_h = left + width + right + 2 * pad, bottom + height + top + 2 * pad
            same = [a for a in self.fig.axes
                    if np.allclose(a.get_position(original=True).bounds, box.bounds)]
            self.fig.set_size_inches(fig_w, fig_h)
            # The figure size snaps to whole pixels at the figure dpi (~0.25 mm at 100 dpi), so the
            # axes are placed against the size it actually took, not the one asked for — otherwise
            # the frame cycles around the target by that step and never settles.
            fig_w, fig_h = self.fig.get_size_inches()
            rect = [(left + pad - in_left) / fig_w, (bottom + pad - in_bottom) / fig_h,
                    box_w / fig_w, box_h / fig_h]
            for a in same:
                a.set_position(rect)
        self.fig.canvas.draw()
        frame = self.ax.get_window_extent(self.fig.canvas.get_renderer()).transformed(to_in)
        got = (frame.width * 25.4, frame.height * 25.4)
        if any(abs(g - w) > 0.01 for g, w in zip(got, self.frame_mm)):
            raise ValueError(f"{self.name}: frame came out {got[0]:.2f} x {got[1]:.2f} mm, "
                             f"not {self.frame_mm[0]} x {self.frame_mm[1]} mm")
        tight = self.fig.get_tightbbox(self.fig.canvas.get_renderer())
        if tight.x0 < -0.01 or tight.y0 < -0.01 or tight.x1 > fig_w + 0.01 or tight.y1 > fig_h + 0.01:
            raise ValueError(f"{self.name}: content falls outside the page")

    def save(self, output_dir, pdf=True):
        """Save this plot as a standalone figure into ``output_dir``.

        Writes both a raster preview (``output_dir/png/<name>.png``, 600 dpi) and a vector
        copy for Illustrator (``output_dir/pdf/<name>.pdf``, fonts embedded), then closes the
        figure. Only meaningful when the plot built its own figure (``ax=None``); a builder
        that composes a shared figure saves the whole figure itself. No-op when the plot is
        not applicable. ``pdf=False`` skips the vector copy (only for a step that explicitly
        waives it, e.g. hundreds of per-molecule terrain maps).
        """
        if not self.is_available:
            return
        import matplotlib.pyplot as plt

        png_dir = os.path.join(output_dir, "png")
        pdf_dir = os.path.join(output_dir, "pdf")
        os.makedirs(png_dir, exist_ok=True)
        if pdf:
            os.makedirs(pdf_dir, exist_ok=True)
        # Make THIS plot's figure current so stylia.save_figure targets it, regardless of how
        # many other figures are open (plots may be constructed before any are saved).
        plt.figure(self.fig.number)
        if self.fixed_page:
            for path in [os.path.join(png_dir, self.name + ".png")] + (
                    [os.path.join(pdf_dir, self.name + ".pdf")] if pdf else []):
                self.fig.savefig(path, dpi=600, transparent=self.transparent)
            plt.close(self.fig)
            return
        if self.frame_mm is not None:
            # Fixed frame: the page is built around it, so no tight crop (it would move the frame).
            self._fix_frame()
            self.fig.savefig(os.path.join(png_dir, self.name + ".png"), dpi=600, transparent=False)
            if pdf:
                self.fig.savefig(os.path.join(pdf_dir, self.name + ".pdf"), dpi=600,
                                 transparent=False)
            plt.close(self.fig)
            return
        stylia.save_figure(os.path.join(png_dir, self.name + ".png"))
        if pdf:
            stylia.save_figure(os.path.join(pdf_dir, self.name + ".pdf"))
        plt.close(self.fig)


class MultiPanelPlot(BasePlot):
    """Base for a panel that owns a stylia figure with more than one axis.

    Bypasses ``BasePlot.__init__`` (which makes a 1x1 figure) and builds an
    ``nrows x ncols`` grid sized from the ``cells`` footprint, setting only the attributes
    ``save()`` needs. Subclasses call :meth:`_new_figure` and draw into the returned axes.
    """

    def _new_figure(self, nrows, ncols, cells, name):
        self.cells = cells
        self.name = name
        self.is_available = True
        rows, cols = cells
        fig, axs = stylia.create_figure(
            nrows, ncols, width=cols / CELLS_PER_WIDTH, height=rows / CELLS_PER_WIDTH
        )
        self.fig = fig
        return axs


class GridPlot(BasePlot):
    """Base for a small-multiples grid — one cell per item, drawn by a supplied ``panel_fn``.

    Owns all the grid scaffolding (columns/rows maths, figure creation, edge-only axis
    labels, hiding trailing empty cells) so every grid figure is laid out identically.
    Subclasses prepare ``items`` and call :meth:`build_grid`; ``panel_fn(ax, item, color,
    xlabel, ylabel)`` draws one cell and ``color_fn(item)`` picks its colour.
    """

    def build_grid(self, items, *, cols, name, panel_fn, color_fn=None,
                   edge_xlabel="", edge_ylabel=""):
        n = len(items)
        self.name = name
        self.is_available = n > 0
        if not self.is_available:
            self.cells = (1, cols)
            return
        cols = min(cols, n)
        rows = math.ceil(n / cols)
        self.cells = (rows, cols)
        fig, axs = stylia.create_figure(
            rows, cols, width=cols / CELLS_PER_WIDTH, height=rows / CELLS_PER_WIDTH
        )
        self.fig = fig
        flat = list(axs.axs_flat)
        color_fn = color_fn or (lambda _it: None)
        for i, item in enumerate(items):
            col = i % cols
            xlabel = edge_xlabel if (i + cols) >= n else ""
            ylabel = edge_ylabel if col == 0 else ""
            panel_fn(axs[i], item, color_fn(item), xlabel, ylabel)
        for ax in flat[n:]:
            ax.axis("off")
        self.ax = flat[0]
