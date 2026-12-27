"""Step 21 figure — panel B: fifteen compound terrain maps on the atlas, each with its name and one class line.

The panel is 4 x 3 cells (120 x 90 mm: two thirds of the 180 mm page width, the height of the legend panel).
It is a 3 x 3 grid; every map is a square, with the compound name (bold), its class and its highest-scoring
province underneath. Relief and contours are those of the step 22 terrain maps; the territory borders are
drawn thinner than on the full-size map so that they do not swamp a 22 mm square.
"""

import numpy as np
from matplotlib.patches import Rectangle

from plotting_base import BasePlot
from plots_atlas_terrain import INK, draw_sheet, draw_terrain

#: Panel size in mm (4 x 3 cells of 30 mm); drawing coordinates are millimetres, y pointing down.
WIDTH_MM = 120.0
HEIGHT_MM = 90.0
COLS = 5
ROWS = 3
MAP_MM = 21.6  # side of each (square) map
EDGE = 1.75  # mm, the legend's side margin: the outer maps sit flush with the legend's frame margins
TOP = 1.2  # mm above the first row of maps: level with the legend's frame (plots_atlas_legend.PAD)
BOTTOM = 88.0  # mm, the panel's lowest ink: level with the end of the legend's key
BAR_H = 1.0  # mm, colour key strip along the bottom
BAR_W = 64.0  # mm
BAR_GAP = 0.725  # mm between the last text line and the colour key; sets row 3 level with the legend miniature's bottom (57.125 mm)
BAR_BELOW = 2.7  # mm under the bar: tick marks and their numbers
TICKS = (0, 25, 50, 75, 100)  # labelled percentiles on the colour key
MINOR_TICKS = (10, 20, 30, 40, 60, 70, 80, 90)
GAP = 0.9  # mm between a map and its first text line
LINE = 2.15  # mm between text lines
FONT = 5.0  # pt, the house annotation size
FRAME_LW = 0.4  # pt, border of each map
LINE_SCALE = 0.4  # contour widths, relative to a full sheet: these maps are about 22 mm
BORDER = {
    "cty_casing": 0.07,
    "cty_white_only": True,
    "prov_casing_lw": 0.18,
    "prov_lw": 0.14,
}


class CompoundPanelPlot(BasePlot):
    """5 x 3 grid of compound maps, each with its name and class, and a colour key."""

    def __init__(self, geo, items, stretch, ax=None, cells=(3, 4)):
        BasePlot.__init__(self, ax=ax, cells=cells)
        self.name = "24_atlas_compounds"
        self.is_available = bool(geo) and len(items) == COLS * ROWS
        canvas = self.ax
        canvas.set_position([0, 0, 1, 1])
        canvas.set_xlim(0, WIDTH_MM)
        canvas.set_ylim(HEIGHT_MM, 0)
        canvas.axis("off")
        canvas.add_patch(
            Rectangle(
                (0, 0),
                WIDTH_MM,
                HEIGHT_MM,
                facecolor="white",
                edgecolor="none",
                zorder=0,
            )
        )
        self._geo = {**geo, "names": []}
        col_pitch = (WIDTH_MM - 2 * EDGE - MAP_MM) / (COLS - 1)
        text_h = GAP + LINE + 1.8  # below a map: gap, two lines
        row_pitch = (BOTTOM - BAR_BELOW - BAR_H - BAR_GAP - TOP - MAP_MM - text_h) / (
            ROWS - 1
        )
        self._colour_key(canvas, stretch)
        for i, item in enumerate(items):
            r, c = divmod(i, COLS)
            x = EDGE + c * col_pitch
            y = TOP + r * row_pitch
            self._map(x, y, item)
            mid = x + MAP_MM / 2
            ty = y + MAP_MM + GAP
            for j, (text, kind) in enumerate(
                (
                    (item["name"], "name"),
                    (item["line1"], "class"),
                )
            ):
                canvas.text(
                    mid,
                    ty + j * LINE,
                    text,
                    fontsize=FONT,
                    fontweight="bold" if kind == "name" else "normal",
                    ha="center",
                    va="top",
                )

    def _colour_key(self, canvas, stretch):
        """Terrain palette with percentile marks, centred along the bottom of the panel.

        With ``stretch`` None (step 22 since 2026-12-08) the palette is the reference-library percentile on a
        fixed scale and the marks are evenly spaced. With (centre, scale) the map colour is a logistic stretch of
        the percentile, so the marks sit where each percentile falls on the palette.
        """
        from atlas_terrain import TERRAIN_CMAP, stretch as logistic

        def position(pct):
            if stretch is None:
                return pct / 100.0
            return float(logistic(pct / 100.0, *stretch))

        x0 = (WIDTH_MM - BAR_W) / 2
        y0 = BOTTOM - BAR_BELOW - BAR_H
        y1 = y0 + BAR_H
        canvas.imshow(
            TERRAIN_CMAP(np.linspace(0, 1, 256))[None, :, :3],
            extent=(x0, x0 + BAR_W, y1, y0),
            aspect="auto",
            zorder=2,
        )
        canvas.add_patch(
            Rectangle(
                (x0, y0),
                BAR_W,
                BAR_H,
                fill=False,
                edgecolor=INK,
                linewidth=FRAME_LW,
                zorder=3,
            )
        )
        for ticks, length in ((MINOR_TICKS, 0.45), (TICKS, 0.8)):
            for pct in ticks:
                x = x0 + BAR_W * position(pct)
                canvas.plot(
                    [x, x],
                    [y1, y1 + length],
                    color=INK,
                    linewidth=FRAME_LW,
                    solid_capstyle="butt",
                    zorder=3,
                )
        for pct in TICKS:
            x = x0 + BAR_W * position(pct)
            canvas.text(x, y1 + 1.0, str(pct), fontsize=FONT, ha="center", va="top")
        canvas.text(
            x0 - 1.0,
            y0 + BAR_H / 2,
            "Percentile",
            fontsize=FONT,
            ha="right",
            va="center_baseline",
        )

    def _map(self, x, y, item):
        ax = self.fig.add_axes(
            [
                x / WIDTH_MM,
                1 - (y + MAP_MM) / HEIGHT_MM,
                MAP_MM / WIDTH_MM,
                MAP_MM / HEIGHT_MM,
            ]
        )
        draw_sheet(ax, self._geo, tint=None, colors=None, tiles=False, border=BORDER)
        for patch in list(ax.patches):
            if patch.get_zorder() in (9, 9.5):
                patch.remove()
        nr, nc = self._geo["shape"]
        draw_terrain(ax, item["t"], item["rgb"], (nr, nc), line_scale=LINE_SCALE)
        ax.set_xlim(0, nc)
        ax.set_ylim(nr, 0)
        ax.add_patch(
            Rectangle(
                (0, 0),
                nc,
                nr,
                fill=False,
                edgecolor=INK,
                linewidth=FRAME_LW,
                zorder=9.5,
            )
        )
