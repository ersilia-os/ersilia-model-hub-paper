"""Step 13 figures — reference-library projection coloured by pathogen activity.

Reads ONLY the small per-method background CSVs written by :func:`eval_projection.run_all` and the
in-memory table of :func:`eval_projection.run_auroc_matched` — never the raw prediction files or the
eos1klk coordinate table. One figure per projection method (:data:`default.PROJECTION_METHODS`:
PCA, UMAP, t-SNE, TMAP), all in the same format (2026-12-06, user-directed): a 2 x 8 grid over the
full print width, one panel per organism in step 10's AUROC-matrix order, each organism's top
``PROJECTION_TOP_N`` compounds (step 10's own aggregate score; a rank cutoff, never a score
threshold) drawn as a density-shaded scatter over the silver full-library density, and the 16th cell
holding a vertical density key. See :class:`AurocMatchedProjectionGridPlot`.

The eos3dys (CoAdd) figure family and the older per-pathogen 4-column grids were removed 2026-12-06
(user-directed).
"""

import os

import matplotlib.colors as mcolors
import numpy as np
import pandas as pd
import stylia as st
from scipy.stats import gaussian_kde

from default import PROJECTION_METHODS, PROJECTION_TOP_N
from plotting_base import MultiPanelPlot
from plotting_colors import hue
from plotting_utils import abbrev, merge_figure_cells, sequential_cmap

BACKGROUND_CMAP = sequential_cmap("silver")

#: Grid for the paper figure: 2 rows x 8 columns, 15 organism panels plus a 16th cell that holds the
#: density colour key. The page is laid out by hand at exactly PAGE_WIDTH_MM wide (2026-12-06,
#: user-directed: the full 183 mm page width), with square panels, so no tight crop is involved.
GRID_ROWS = 2
GRID_COLS = 8
GRID_CELLS = (1.65, 5.94)  # starting canvas only; the page is resized in _layout
PAGE_WIDTH_MM = 183.0
#: Horizontal gap between panels, the band above each panel for its title, the gap between the two
#: rows and the bottom margin, in mm. The page adds stylia's usual white border (savefig.pad_inches)
#: on every side, inside the PAGE_WIDTH_MM.
PANEL_GAP_MM = 2.0
TITLE_BAND_MM = 3.6
ROW_GAP_MM = 1.0
BOTTOM_MM = 0.3
#: Length of the density key's bar (2026-12-06, user-directed: kept at its length before the page
#: was widened to 183 mm), centred vertically in the key cell.
KEY_BAR_MM = 16.0

#: Fixed axis range for every method (user-directed for UMAP, applied to all four 2026-12-06). The
#: eos1klk layouts are all scaled to about [-1, 1]; UMAP and t-SNE reach about ±1.15, so a thin
#: sliver of background and possibly a few top-1000 points near the outer edge fall outside this
#: frame and are not drawn. PCA and TMAP fit inside it.
PANEL_LIM = (-1, 1)

#: One shared density colormap across all panels: cobalt -> periwinkle -> crimson, low to high
#: (2026-12-06, user-chosen from five candidates). Same blue-to-red reading as the earlier reversed
#: crimson_cobalt, without its white middle, which blended into the grey background.
DENSITY_CMAP = mcolors.LinearSegmentedColormap.from_list(
    "density", [hue("cobalt"), hue("periwinkle"), hue("crimson")])

#: Scatter marker size (user-directed 2026-09-01): ~22 mm panels read better with a fine mark.
POINT_SIZE = 2.5


def _pivot(df, value_col, n_bins):
    """Tidy ``bin_i, bin_j, value_col`` rows -> a ``(n_bins, n_bins)`` array, NaN where missing."""
    arr = np.full((n_bins, n_bins), np.nan)
    if len(df):
        arr[df["bin_i"].to_numpy(), df["bin_j"].to_numpy()] = df[value_col].to_numpy()
    return arr


def _grid_extent(df):
    """``(xmin, xmax, ymin, ymax)`` cell EDGES from a tidy grid's cell-CENTER columns.

    ``imshow`` needs this passed explicitly as ``extent=`` — left to its default it draws in
    pixel-index coordinates (``0..n_bins``), not the real projection coordinates the top-N scatter
    is plotted in, and the two would silently disagree (the scatter would collapse into whatever
    tiny corner ``[-1, 1]``-ish data occupies inside a ``[0, 60]``-ish image).
    """
    xs, ys = np.sort(df["x_center"].unique()), np.sort(df["y_center"].unique())
    dx = (xs[-1] - xs[0]) / (len(xs) - 1) if len(xs) > 1 else 1.0
    dy = (ys[-1] - ys[0]) / (len(ys) - 1) if len(ys) > 1 else 1.0
    return (xs[0] - dx / 2, xs[-1] + dx / 2, ys[0] - dy / 2, ys[-1] + dy / 2)


def _background_layer(background):
    """``(density array, imshow extent, norm)`` for the shared silver full-library layer.

    The norm clips at the 99th percentile so that a handful of very dense cells cannot wash out the
    rest of the map. A missing/empty background gives ``(None, None, norm)``, which every panel
    treats as "draw the overlay only" rather than failing.
    """
    n_bins = int(max(background["bin_i"].max(), background["bin_j"].max()) + 1) \
        if len(background) else 0
    arr = _pivot(background, "n_compounds", n_bins) if n_bins else None
    extent = _grid_extent(background) if n_bins else None
    vmax = float(np.nanpercentile(arr, 99)) if arr is not None else 1.0
    return arr, extent, mcolors.Normalize(vmin=0.0, vmax=vmax or 1.0)


def _draw_background(ax, arr, extent, norm):
    """Draw the silver density layer. ``.T`` because ``_pivot`` is indexed ``[bin_i, bin_j]``."""
    if arr is not None:
        ax.imshow(arr.T, origin="lower", cmap=BACKGROUND_CMAP, norm=norm, extent=extent,
                  aspect="auto")


def density_scatter(ax, x, y, cmap=None, size=POINT_SIZE):
    """Scatter coloured by each point's own kernel density, min-max normalised per panel.

    Shared by steps 13, 14 and 16 (2026-12-07, user-directed: one colour scale across the projection
    figures). Sparsest points are drawn first, densest last: with a single ``scatter()`` call, array
    order IS z-order, so a crowded cluster is never painted over by sparse points that happen to sit
    later. Fewer than three points cannot fit a kernel density, so they are drawn in the colour of
    the low end of the scale.
    """
    cmap = DENSITY_CMAP if cmap is None else cmap
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    valid = np.isfinite(x) & np.isfinite(y)
    x, y = x[valid], y[valid]
    if len(x) >= 3:
        try:
            density = gaussian_kde(np.vstack([x, y]))(np.vstack([x, y]))
        except np.linalg.LinAlgError:  # all points on one line: no 2-D density
            density = None
        if density is not None:
            order = np.argsort(density)
            x, y, density = x[order], y[order], density[order]
            norm = mcolors.Normalize(vmin=float(density.min()), vmax=float(density.max()))
            ax.scatter(x, y, c=density, cmap=cmap, norm=norm, s=size, edgecolors="none", zorder=3)
            return
    ax.scatter(x, y, color=cmap(0.0), s=size, edgecolors="none", zorder=3)


def density_key(fig, cax, cmap=None):
    """Style ``cax`` as the vertical density key: "Low" at the bottom, "High" at the top, and
    "Relative density" on two lines beside the middle of the bar. Shared by steps 13, 14 and 16.
    Each panel's density is min-max normalised on its own, so the key has only its two ends."""
    from matplotlib.cm import ScalarMappable

    cmap = DENSITY_CMAP if cmap is None else cmap
    cb = fig.colorbar(ScalarMappable(cmap=cmap, norm=mcolors.Normalize(0, 1)),
                      cax=cax, orientation="vertical", ticks=[0, 1])
    cb.ax.set_yticklabels(["Low", "High"], fontsize=st.FONTSIZE)
    # Labels inside the bar's span, so they stay clear of the cell edges.
    low, high = cb.ax.get_yticklabels()
    low.set_va("bottom")
    high.set_va("top")
    pad = 1.5
    cb.ax.tick_params(length=0, pad=pad)
    cb.outline.set_linewidth(0.5)
    cax.annotate("Relative\ndensity", xy=(1, 0.5), xycoords="axes fraction",
                 xytext=(pad, 0), textcoords="offset points", ha="left", va="center",
                 fontsize=st.FONTSIZE, linespacing=1.1)
    return cb


def place_density_key(fig, left_in, centre_in, caption=None, cmap=None):
    """A :func:`density_key` at a fixed place on a grid figure (steps 14 and 16).

    The bar is ``KEY_BAR_MM`` long and as wide as step 13's (7% of its panel side), its left edge at
    ``left_in`` and its middle at ``centre_in`` (figure inches, measured after the grid's
    ``tight_layout``). ``caption`` says what the points are; it sits above the bar, left-aligned.
    The axes is added outside the grid's gridspec, so a later ``tight_layout`` leaves it alone.
    """
    w_in, h_in = fig.get_size_inches()
    bar_h = KEY_BAR_MM / 25.4
    bar_w = 0.07 * _panel_side() / 25.4
    cax = fig.add_axes([left_in / w_in, (centre_in - bar_h / 2) / h_in, bar_w / w_in, bar_h / h_in])
    density_key(fig, cax, cmap)
    if caption:
        cax.annotate(caption, xy=(0, 1), xycoords="axes fraction", xytext=(0, 4),
                     textcoords="offset points", ha="left", va="bottom", fontsize=st.FONTSIZE,
                     linespacing=1.1)
    return cax


def _panel_side():
    """Side of one square panel in mm: the page width minus stylia's border on both sides, shared
    by GRID_COLS panels and their gaps."""
    import matplotlib

    border = matplotlib.rcParams["savefig.pad_inches"] * 25.4
    return (PAGE_WIDTH_MM - 2 * border - (GRID_COLS - 1) * PANEL_GAP_MM) / GRID_COLS


class AurocMatchedProjectionGridPlot(MultiPanelPlot):
    """One method's top-1000-per-organism grid, ordered to match step 10's AUROC matrix exactly.

    Reads :func:`eval_projection.auroc_matched_top_n_per_organism`'s table: the AUROC matrix's OWN
    rank-pct-averaged per-organism top-N compounds, in the AUROC matrix's own
    phylogeny-within-class row order. A 2x8 grid over the full print width, the last cell holding a
    vertical density key, with a density-shaded scatter. The same compounds are drawn in every
    method's figure; only the coordinates change.

    Axis chrome (ticks, frame, x/y labels) is dropped entirely — there are 15 identical panels and
    nothing unit-specific to label.
    """

    def __init__(self, background, table, method, cells=GRID_CELLS, top_n=PROJECTION_TOP_N,
                 cmap=None, name=None):
        self.name = name or f"13_{method}_top{top_n}_pathogens"
        # Overridable so colormap candidates can be drawn side by side before one is chosen.
        self.cmap = DENSITY_CMAP if cmap is None else cmap
        self.is_available = len(table) > 0
        if not self.is_available:
            self.cells = cells
            return

        self.bg_arr, self._bg_extent, self._bg_norm = _background_layer(background)
        axs = self._new_figure(GRID_ROWS, GRID_COLS, cells, self.name)

        organisms = (table[["organism", "phylo_position"]]
                    .drop_duplicates().sort_values("phylo_position"))
        flat = list(axs.axs_flat)
        for ax, row in zip(flat, organisms.itertuples()):
            g = table[table["organism"] == row.organism]
            self._panel(ax, row.organism,
                       g[f"{method}_x"].to_numpy(), g[f"{method}_y"].to_numpy())
        # Trailing cells: the first spare one holds the colour key, any others stay blank.
        spare = flat[len(organisms):]
        for ax in spare:
            ax.axis("off")
        if spare:
            self._density_key(spare[0])
        self.ax = flat[0]
        self._layout(flat)

    def _layout(self, flat):
        """Place every cell by hand so the page is exactly PAGE_WIDTH_MM wide with square panels.

        The page includes stylia's usual white border (``savefig.pad_inches`` on every side, as a
        tight-cropped figure gets), so the panels span PAGE_WIDTH_MM minus two borders. Raises if
        any text falls outside the panels' area.
        """
        import matplotlib

        self.fixed_page = True
        self.fig.set_layout_engine("none")
        border = matplotlib.rcParams["savefig.pad_inches"] * 25.4
        side = _panel_side()
        content_h = (GRID_ROWS * (TITLE_BAND_MM + side) + (GRID_ROWS - 1) * ROW_GAP_MM
                     + BOTTOM_MM)
        height = content_h + 2 * border
        # The figure size snaps to whole pixels at the figure dpi; at the default 100 dpi 183 mm
        # becomes 182.88 mm. 254 dpi is 10 px per mm, so the width is exact.
        self.fig.set_dpi(254)
        self.fig.set_size_inches(PAGE_WIDTH_MM / 25.4, height / 25.4)
        w_mm = self.fig.get_size_inches()[0] * 25.4
        if abs(w_mm - PAGE_WIDTH_MM) > 0.01:
            raise ValueError(f"{self.name}: page came out {w_mm:.2f} mm wide, not {PAGE_WIDTH_MM}")
        for i, ax in enumerate(flat):
            r, c = divmod(i, GRID_COLS)
            x0 = border + c * (side + PANEL_GAP_MM)
            top = height - border - r * (TITLE_BAND_MM + side + ROW_GAP_MM) - TITLE_BAND_MM
            ax.set_position([x0 / PAGE_WIDTH_MM, (top - side) / height,
                             side / PAGE_WIDTH_MM, side / height])
        self.cells = (round(height / 30, 3), round(PAGE_WIDTH_MM / 30, 3))
        self.fig.canvas.draw()
        tight = self.fig.get_tightbbox(self.fig.canvas.get_renderer())
        w, h = self.fig.get_size_inches()
        b = border / 25.4
        if (tight.x0 < b - 0.001 or tight.y0 < b - 0.001 or tight.x1 > w - b + 0.001
                or tight.y1 > h - b + 0.001):
            raise ValueError(f"{self.name}: content reaches into the page border")

    def _density_key(self, ax):
        """Vertical colour key for the per-panel point density, drawn inside the spare grid cell.

        Vertical (2026-12-06, user-directed): a KEY_BAR_MM bar centred on the cell's left edge,
        styled by :func:`density_key`.
        """
        frac = KEY_BAR_MM / _panel_side()
        density_key(self.fig, ax.inset_axes([0.0, (1 - frac) / 2, 0.07, frac]), self.cmap)

    def _panel(self, ax, organism, x, y):
        _draw_background(ax, self.bg_arr, self._bg_extent, self._bg_norm)

        density_scatter(ax, x, y, self.cmap)

        ax.set_xlim(*PANEL_LIM)
        ax.set_ylim(*PANEL_LIM)
        ax.set_aspect("equal")
        ax.axis("off")

        # A real axis title (centred, 2026-12-06), not in-panel text: it sits in the space matplotlib reserves
        # above the axes, so it can never land on top of a scatter point — the same mechanism
        # plotting_utils.roc_panel uses for its own per-cell identifier. axis("off") still leaves it
        # visible (it hides ticks/spines/x-y labels, not the title).
        ax.set_title(abbrev(organism), loc="center", fontsize=st.FONTSIZE, pad=3)


# --------------------------------------------------------------------------- #
# Entry point                                                                  #
# --------------------------------------------------------------------------- #
def _read(output_dir, fname, **kw):
    path = os.path.join(output_dir, fname)
    return pd.read_csv(path, **kw) if os.path.exists(path) else pd.DataFrame()


def save_projection_figures(output_dir, table, top_n=PROJECTION_TOP_N):
    """Build one :class:`AurocMatchedProjectionGridPlot` per projection method and record the
    footprints in ``figure_cells.json``.

    ``table`` is :func:`eval_projection.auroc_matched_top_n_per_organism`'s table, carrying every
    method's ``{method}_x`` / ``{method}_y``.
    """
    footprints = {}
    for method in PROJECTION_METHODS:
        background = _read(output_dir, f"13_{method}_background.csv")
        plot = AurocMatchedProjectionGridPlot(background, table, method, top_n=top_n)
        if plot.is_available:
            plot.save(output_dir)
            footprints[plot.name] = list(plot.cells)
            print(f"  figure: {plot.name}")
        else:
            print(f"  [skip figure] {plot.name}: insufficient data")
    merge_figure_cells(output_dir, footprints)
