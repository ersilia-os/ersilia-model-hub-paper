"""Small-multiples grid of one 2D projection map (step x08), in the style of step 13's projection grids.

Each panel draws the same background compounds in silver with no frame, ticks or axis labels (as
:class:`plots_projection.AurocMatchedProjectionGridPlot`), dot size following local density, and a
subset of compounds on top. A subset is drawn either as step 13 draws its top compounds (coloured by
their own relative density with :func:`plots_projection.density_scatter`, densest on top) or in plain
crimson. Example compounds can be ringed and named on any panel. Each panel has a centred title above it. When any panel is density-coloured, step 13's
vertical "Relative density" key sits to the right of the first row. The page is laid out by hand at
PAGE_WIDTH_MM.
"""

import matplotlib
import matplotlib.colors as mcolors
import numpy as np
import stylia as st
from matplotlib import patheffects
from matplotlib.cm import ScalarMappable
from scipy.stats import gaussian_kde

from plots_projection import DENSITY_CMAP, density_scatter
from plotting_base import CELL_MM, MultiPanelPlot
from plotting_colors import X08_EXAMPLE_COLOR, X08_HIGHLIGHT_COLOR, X08_POINT_COLOR

# How a highlighted subset is drawn: coloured by relative density as in step 13, plain crimson, or
# one colour per class group (``group`` column) with a legend (user decisions 2026-12-15).
STYLES = ("density", "crimson", "classes")
# Marker area (pt^2) scaled by local density: SIZE_MIN at the sparsest point, SIZE_MAX at the
# densest (bigger in dense regions; user decision 2026-12-15).
SIZE_MIN = 0.3
SIZE_MAX = 2.5
# Marker area (pt^2) of a highlighted compound (user decision 2026-12-15; step 13 uses 2.5).
HIGHLIGHT_SIZE = 4.0
# Grey points are half transparent so dense regions read darker.
GREY_ALPHA = 0.5
# One window for every panel. Step 13 uses [-1, 1]; t-SNE reaches 1.085 in the x08 sample, so the
# window is [-1.1, 1.1] (narrowed from 1.15 on 2026-12-15, user decision, to make the maps bigger)
# and every point stays in view.
PANEL_LIM = (-1.1, 1.1)

# Page layout (mm). Full house print width (6 cells). Square panels, equally spaced horizontally and
# vertically (user decision 2026-12-15): one PANEL_GAP_MM between columns. Above every row sits a
# TITLE_BAND_MM band for the two-line titles (model id, then what is shown; user decision
# 2026-12-15), so the vertical gap between rows is that band.
PAGE_WIDTH_MM = 6 * CELL_MM
PANEL_GAP_MM = 2.5
BOTTOM_MM = 0.3
# Gap between the title and the top of the panel.
TITLE_PAD_MM = 0.5
TITLE_BAND_MM = 6.5
# Density key: small, in the empty corners where the first two columns of both rows meet (user
# decision 2026-12-15; until then in a column left of the first panel). Bar KEY_BAR_MM x
# KEY_BAR_WIDTH_MM, "High" / "Low" to its left and "Relative density" above it, at KEY_FONT_SCALE of
# the house font size. KEY_SHIFT_MM (x, y) moves the bar from the meeting point so the whole key,
# labels included, sits centred there.
KEY_SHIFT_MM = (2.0, -1.5)
KEY_BAR_MM = 9.0
KEY_BAR_WIDTH_MM = 1.2
KEY_FONT_SCALE = 0.85
# Class labels of a "classes" panel: written in the group's dark shade (CLASS_LABEL_SHADE of its
# colour map), joined to the group's densest point by a curved line (user decision 2026-12-15).
CLASS_LABEL_SHADE = 0.85
CLASS_LINE_RAD = 0.3
CLASS_LINE_WIDTH = 0.5
# Example compounds: a filled black dot (area EXAMPLE_RING_SIZE pt^2, edge EXAMPLE_RING_WIDTH pt) on the
# compound, named with a curved line as the class labels (user decision 2026-12-15).
EXAMPLE_RING_SIZE = 6.0
EXAMPLE_RING_WIDTH = 0.4
# Outlines of dense regions on the example map: KDE evaluated on an OUTLINE_GRID x OUTLINE_GRID grid
# over PANEL_LIM, contour line OUTLINE_WIDTH pt (user decision 2026-12-15).
OUTLINE_GRID = 300
OUTLINE_WIDTH = 0.6
# The region inside an outline is filled faintly in its colour (user decision 2026-12-15).
OUTLINE_FILL_ALPHA = 0.12
# Region labels carry a white halo OUTLINE_HALO_WIDTH pt wide so they read on the grey map (user
# request 2026-12-15).
OUTLINE_HALO_WIDTH = 1.5
# In the PDF, the background and highlight dots (zorder 1 and 3) are stored as one 600 dpi raster
# layer per panel, which keeps the file light; outlines (4), labels (5) and example compounds (6)
# stay vector and editable (user request 2026-12-17). The PNG is unaffected.
DOT_RASTER_ZORDER = 3.5


def density_sizes(x, y):
    """Marker areas from a Gaussian KDE of the points (Scott's bandwidth), bigger where denser.

    One KDE over n points evaluated at the same n points: O(n^2), a few seconds for 25,000.
    """
    xy = np.vstack([x, y])
    density = gaussian_kde(xy)(xy)
    scaled = (density - density.min()) / (density.max() - density.min())
    return SIZE_MIN + scaled * (SIZE_MAX - SIZE_MIN)


def small_density_key(fig, cax, cmap=DENSITY_CMAP):
    """A small vertical relative-density key: "High" / "Low" left of the bar, caption above."""
    size = st.FONTSIZE * KEY_FONT_SCALE
    cb = fig.colorbar(
        ScalarMappable(cmap=cmap, norm=mcolors.Normalize(0, 1)),
        cax=cax,
        orientation="vertical",
        ticks=[0, 1],
    )
    cb.ax.yaxis.set_ticks_position("left")
    cb.ax.set_yticklabels(["Low", "High"], fontsize=size)
    low, high = cb.ax.get_yticklabels()
    low.set_va("bottom")
    high.set_va("top")
    cb.ax.tick_params(length=0, pad=1.5)
    cb.outline.set_linewidth(0.5)
    cax.annotate(
        "Relative\ndensity",
        xy=(1, 1),
        xycoords="axes fraction",
        xytext=(0, 3),
        textcoords="offset points",
        ha="right",
        va="bottom",
        fontsize=size,
        linespacing=1.1,
    )
    return cb


def class_label(ax, x, y, text, cmap, lx, ly, ha):
    """Label a class group at (lx, ly), with a curved line to its densest point (Gaussian KDE)."""
    xy = np.vstack([x, y])
    peak = int(np.argmax(gaussian_kde(xy)(xy)))
    colour = cmap(CLASS_LABEL_SHADE)
    ax.annotate(
        text,
        xy=(x[peak], y[peak]),
        xytext=(lx, ly),
        ha=ha,
        va="center",
        fontsize=st.FONTSIZE,
        color=colour,
        zorder=5,
        annotation_clip=False,
        arrowprops={
            "arrowstyle": "-",
            "color": colour,
            "lw": CLASS_LINE_WIDTH,
            "shrinkA": 1,
            "shrinkB": 0,
            "connectionstyle": f"arc3,rad={CLASS_LINE_RAD}",
        },
    )


def example_marker(ax, x, y, text, lx, ly, ha):
    """Mark one compound at (x, y) with a filled dot and name it at (lx, ly), joined by a curved line."""
    ax.scatter(
        [x],
        [y],
        s=EXAMPLE_RING_SIZE,
        facecolors=X08_EXAMPLE_COLOR,
        edgecolors=X08_EXAMPLE_COLOR,
        linewidths=EXAMPLE_RING_WIDTH,
        zorder=6,
    )
    ax.annotate(
        text,
        xy=(x, y),
        xytext=(lx, ly),
        ha=ha,
        va="center",
        fontsize=st.FONTSIZE,
        color=X08_EXAMPLE_COLOR,
        zorder=6,
        annotation_clip=False,
        arrowprops={
            "arrowstyle": "-",
            "color": X08_EXAMPLE_COLOR,
            "lw": CLASS_LINE_WIDTH,
            "shrinkA": 1,
            "shrinkB": 1.2,
            "connectionstyle": f"arc3,rad={CLASS_LINE_RAD}",
        },
    )


def density_outline(ax, x, y, level, colour, text, lx, ly, ha, bandwidth=1.0):
    """Outline where points (x, y) are densest: the contour at ``level`` of their peak KDE density.

    ``bandwidth`` scales Scott's bandwidth. The region inside is filled faintly
    (OUTLINE_FILL_ALPHA). The label sits at (lx, ly), in ``colour``, bold with a white halo so the
    colour reads, with no line.
    """
    kde = gaussian_kde(np.vstack([x, y]))
    kde.set_bandwidth(kde.factor * bandwidth)
    grid = np.linspace(*PANEL_LIM, OUTLINE_GRID)
    gx, gy = np.meshgrid(grid, grid)
    z = kde(np.vstack([gx.ravel(), gy.ravel()])).reshape(gx.shape)
    ax.contourf(
        gx,
        gy,
        z / z.max(),
        levels=[level, 1.0 + 1e-9],
        colors=[colour],
        alpha=OUTLINE_FILL_ALPHA,
        zorder=4,
    )
    ax.contour(
        gx,
        gy,
        z / z.max(),
        levels=[level],
        colors=[colour],
        linewidths=OUTLINE_WIDTH,
        zorder=4,
    )
    ax.text(
        lx,
        ly,
        text,
        ha=ha,
        va="center",
        fontsize=st.FONTSIZE,
        fontweight="bold",
        color=colour,
        zorder=5,
        path_effects=[
            patheffects.withStroke(linewidth=OUTLINE_HALO_WIDTH, foreground="white")
        ],
    )


def background_panel(ax, x, y, sizes):
    """Draw the silver background map into ``ax``, square, with no frame or axes."""
    ax.scatter(
        x, y, s=sizes, color=X08_POINT_COLOR, alpha=GREY_ALPHA, edgecolors="none"
    )
    ax.set_xlim(*PANEL_LIM)
    ax.set_ylim(*PANEL_LIM)
    ax.set_aspect("equal")
    ax.axis("off")
    ax.set_rasterization_zorder(DOT_RASTER_ZORDER)


class ProjectionGridPlot(MultiPanelPlot):
    """The same projection map repeated in an ``nrows x ncols`` grid of square panels.

    Parameters
    ----------
    data : pandas.DataFrame
        Background compounds, with columns ``{method}_x`` and ``{method}_y``.
    grid : tuple of int
        ``(nrows, ncols)``.
    highlights : dict
        ``{slot: (table, title, style)}``; slots count row by row from 0 (top left). ``table`` has
        ``{method}_x`` / ``{method}_y`` of the compounds drawn on top (they need not be in
        ``data``); ``style`` is one of STYLES.
    class_cmaps : dict
        ``{group: colormap}`` for a "classes" panel, in drawing order (later groups on top). Each
        group is shaded by its own relative density on its colour map.
    class_labels : dict
        ``{group: (x, y, ha)}``: where each group's label sits in the panel (data coordinates)
        and its horizontal alignment. A curved line joins it to the group's densest point.
    examples : dict
        ``{slot: (table, labels)}``: compounds ringed and named on that panel. ``table`` has
        ``name`` and the ``{method}_x`` / ``{method}_y`` columns; ``labels`` is ``{name: (x, y,
        ha)}``, where each name sits (data coordinates) and its horizontal alignment.
    outlines : dict
        ``{slot: [(table, colour, label, (x, y, ha), bandwidth), ...]}``: on that panel, outline where each
        table's points (``{method}_x`` / ``{method}_y``) are densest, at ``outline_level``.
    outline_level : float
        Contour level as a fraction of each table's peak KDE density.
    method : str
        Projection method, the prefix of the coordinate columns (``pca``, ``umap``, ``tsne``,
        ``tmap``).
    name : str
        Output file stem.

    Raises
    ------
    ValueError
        If a style is not one of STYLES, if a classes panel lacks colour maps or labels, or if
        content reaches into the page border.
    """

    def __init__(
        self,
        data,
        grid=(2, 5),
        highlights=None,
        class_cmaps=None,
        class_labels=None,
        examples=None,
        outlines=None,
        outline_level=0.35,
        method="tsne",
        name="tsne_grid",
    ):
        highlights = highlights or {}
        bad = {style for _, _, style in highlights.values()} - set(STYLES)
        if bad:
            raise ValueError(f"styles must be among {STYLES}, not {sorted(bad)}")
        styles = {style for _, _, style in highlights.values()}
        self.class_cmaps = class_cmaps or {}
        self.class_labels = class_labels or {}
        if "classes" in styles and set(self.class_labels) != set(self.class_cmaps):
            raise ValueError(
                "a classes panel needs a colour map and a label for every group"
            )
        self.with_key = "density" in styles
        self.nrows, self.ncols = grid
        axs = self._new_figure(self.nrows, self.ncols, cells=(3, 6), name=name)
        # stylia's axs[i] restyles the axis (placeholder labels) on every lookup: take each axis once.
        panels = [axs[i] for i in range(self.nrows * self.ncols)]
        x, y = data[f"{method}_x"].to_numpy(), data[f"{method}_y"].to_numpy()
        sizes = density_sizes(x, y)
        titles = []
        for i, ax in enumerate(panels):
            background_panel(ax, x, y, sizes)
            for table, colour, label, (lx, ly, ha), bw in (outlines or {}).get(i, []):
                density_outline(
                    ax,
                    table[f"{method}_x"].to_numpy(),
                    table[f"{method}_y"].to_numpy(),
                    outline_level,
                    colour,
                    label,
                    lx,
                    ly,
                    ha,
                    bw,
                )
            if examples and i in examples:
                table, labels = examples[i]
                for row in table.itertuples():
                    example_marker(
                        ax,
                        getattr(row, f"{method}_x"),
                        getattr(row, f"{method}_y"),
                        row.name,
                        *labels[row.name],
                    )
            if i not in highlights:
                titles.append("")
                continue
            subset, title, style = highlights[i]
            hx, hy = subset[f"{method}_x"], subset[f"{method}_y"]
            if style == "density":
                density_scatter(ax, hx, hy, size=HIGHLIGHT_SIZE)
            elif style == "classes":
                for group, cmap in self.class_cmaps.items():
                    rows = (subset["group"] == group).to_numpy()
                    gx, gy = hx[rows].to_numpy(), hy[rows].to_numpy()
                    density_scatter(ax, gx, gy, cmap=cmap, size=HIGHLIGHT_SIZE)
                    class_label(ax, gx, gy, group, cmap, *self.class_labels[group])
            else:
                ax.scatter(
                    hx,
                    hy,
                    s=HIGHLIGHT_SIZE,
                    color=X08_HIGHLIGHT_COLOR,
                    edgecolors="none",
                    zorder=3,
                )
            titles.append(title)
        self.ax = panels[0]
        self._layout(panels, titles)

    def _layout(self, panels, titles):
        """Place every panel, its title and the density key by hand at exactly PAGE_WIDTH_MM wide.

        Same approach as step 13: the page includes stylia's white border on every side. Raises if
        any content reaches into that border.
        """
        self.fixed_page = True
        self.fig.set_layout_engine("none")
        border = matplotlib.rcParams["savefig.pad_inches"] * 25.4
        side = (
            PAGE_WIDTH_MM - 2 * border - (self.ncols - 1) * PANEL_GAP_MM
        ) / self.ncols
        band = TITLE_BAND_MM
        height = self.nrows * (band + side) + BOTTOM_MM + 2 * border
        # 254 dpi is 10 px per mm, so the page size is exact.
        self.fig.set_dpi(254)
        self.fig.set_size_inches(PAGE_WIDTH_MM / 25.4, height / 25.4)

        def box(x0, bottom, w, h):
            return [x0 / PAGE_WIDTH_MM, bottom / height, w / PAGE_WIDTH_MM, h / height]

        for i, (ax, title) in enumerate(zip(panels, titles)):
            r, c = divmod(i, self.ncols)
            x0 = border + c * (side + PANEL_GAP_MM)
            top = height - border - band - r * (side + band)
            ax.set_position(box(x0, top - side, side, side))
            if title:
                # An empty holder right above the panel carries the title, so every title sits at
                # the same height whatever the panel's content.
                holder = self.fig.add_axes(box(x0, top + TITLE_PAD_MM, side, 0.01))
                holder.axis("off")
                holder.set_title(title, loc="center", fontsize=st.FONTSIZE, pad=0)
        if self.with_key:
            # Small vertical key where the corners of the first two columns of both rows meet.
            mid_x = border + side + PANEL_GAP_MM / 2 + KEY_SHIFT_MM[0]
            mid_y = height - border - band - side - band / 2 + KEY_SHIFT_MM[1]
            small_density_key(
                self.fig,
                self.fig.add_axes(
                    box(
                        mid_x - KEY_BAR_WIDTH_MM / 2,
                        mid_y - KEY_BAR_MM / 2,
                        KEY_BAR_WIDTH_MM,
                        KEY_BAR_MM,
                    )
                ),
            )
        self.cells = (round(height / CELL_MM, 3), round(PAGE_WIDTH_MM / CELL_MM, 3))
        self.fig.canvas.draw()
        renderer = self.fig.canvas.get_renderer()
        tight = self.fig.get_tightbbox(renderer)
        w, h = self.fig.get_size_inches()
        b = border / 25.4
        if (
            tight.x0 < b - 0.001
            or tight.y0 < b - 0.001
            or tight.x1 > w - b + 0.001
            or tight.y1 > h - b + 0.001
        ):
            raise ValueError(f"{self.name}: content reaches into the page border")
