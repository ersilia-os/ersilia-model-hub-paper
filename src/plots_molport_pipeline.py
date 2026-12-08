"""MolPort selection pipeline: blank atlas maps joined by bands, one band per filtering step.

The panel is 2 x 6 cells (180 x 60 mm, the full page width under the legend and the fifteen-map panel). Each
dataset of the step 26 selection tree is a blank 21.6 mm atlas map (the size of the maps in the fifteen-map
panel): country borders solid, province borders dashed. Bands join the maps, one per step, F1 to F6. A band's
width follows the number of compounds the step keeps, on a log scale; its colour is the atlas country of the
step's models. The top-left corner lists the models of each step.
"""

import math

import numpy as np
from matplotlib.collections import LineCollection
from matplotlib.patches import PathPatch, Rectangle
from matplotlib.path import Path

from plots_atlas import COUNTRY_HUES
from plots_atlas_terrain import INK
from plotting_base import BasePlot
from plotting_colors import hue

#: Panel size in mm; drawing coordinates are millimetres, y pointing down.
WIDTH_MM = 180.0
HEIGHT_MM = 60.0
MAP_MM = (
    21.6  # side of each map, as in the fifteen-map panel (plots_atlas_compounds.MAP_MM)
)
EDGE = 1.75  # mm, side margin: as in the fifteen-map panel
COLS = 5  # map columns
PITCH = (WIDTH_MM - 2 * EDGE - MAP_MM) / (COLS - 1)
TOP_Y = 1.2  # mm, top of the branch row (level with the frames of the panels above)
BOT_Y = 31.4  # mm, top of the main row
FONT = 5.0  # pt, the house annotation size
LINE = 2.15  # mm between text lines
GAP = 0.9  # mm between a map and its name
MM_PER_DECADE = 1.3  # band width, mm per log10 of compounds kept
ELBOW = 2.6  # mm, inner radius of a branch's bend
FRAME_LW = 0.4  # pt, map frame (as in the fifteen-map panel)
COUNTRY_LW = 0.45  # pt
PROVINCE_LW = 0.26  # pt
PROVINCE_DASH = (
    6.0,
    4.4,
)  # in units of PROVINCE_LW (matplotlib scales dashes by line width)

#: Steps in the order of scripts/26_molport_recipes.py: (dataset kept, atlas countries of the band's colour,
#: models). The model lists mirror the step 26 rules (config/molport_endpoints.csv); update both together.
STEPS = {
    "F1": (
        "molport_a",
        (
            "Drug-likeness and synthesis",
            "ADMET",
        ),  # drug-likeness and alerts, then toxicity
        "eos7m30 eos12x7 eos2xeq eos7ye0 eos42ez eos3dys",
    ),
    "F2": ("molport_ab", ("Antiparasitic",), "eos4rta eos4zfy eos4an7"),
    "F3": (
        "molport_ac",
        ("Antibacterial",),
        "eos5nqn eos4e40 eos3804 eos5eya eos2e3s eos6wb7 eos9bpi eos21dr eos3dys eos3f8h",
    ),
    "F4": ("molport_acd", ("Antibiotic classes",), "eos19mt eos2xeq eos6ojg eos11sm"),
    "F5": (
        "molport_acde",
        ("Antibacterial",),
        "eos18ie eos8lcw eos81zy eos5q52 eos3dys eos3f8h",
    ),
    "F6": (
        "molport_acdf",
        ("Antibacterial",),
        "eos18ie eos8lcw eos81zy eos5q52 eos3dys eos3f8h",
    ),
}
#: Maps: (name, column, row); row 0 is the branch row on top.
NODES = (
    ("All MolPort", 0, 1),
    ("Screenable", 1, 1),
    ("Gram-negative", 2, 1),
    ("Novel", 3, 1),
    ("Narrow spectrum", 4, 1),
    ("Malaria", 2, 0),
    ("Broad spectrum", 4, 0),
)
#: Bands: step, source column, target column, branch (rises to the top row) or straight.
BANDS = (
    ("F1", 0, 1, False),
    ("F3", 1, 2, False),
    ("F4", 2, 3, False),
    ("F5", 3, 4, False),
    ("F2", 1, 2, True),
    ("F6", 3, 4, True),
)
LEGEND_IDS_PER_LINE = 6
LEGEND_INDENT = 4.4  # mm, from the step label to the model ids


def band_width(compounds):
    """Band width in mm for a step that keeps ``compounds`` compounds (log scale)."""
    return MM_PER_DECADE * math.log10(compounds)


def _x(col):
    return EDGE + col * PITCH


def _y(row):
    return TOP_Y if row == 0 else BOT_Y


class MolportPipelinePlot(BasePlot):
    """The step 26 selection tree as blank atlas maps joined by bands."""

    def __init__(self, geo, counts, ax=None, cells=(2, 6)):
        BasePlot.__init__(self, ax=ax, cells=cells)
        self.name = "34_molport_pipeline"
        self.is_available = bool(geo) and all(s[0] in counts for s in STEPS.values())
        canvas = self.ax
        canvas.set_position([0, 0, 1, 1])
        canvas.set_xlim(0, WIDTH_MM)
        canvas.set_ylim(HEIGHT_MM, 0)
        canvas.axis("off")
        canvas.add_patch(
            Rectangle((0, 0), WIDTH_MM, HEIGHT_MM, facecolor="white", edgecolor="none")
        )
        if not self.is_available:
            return
        self._geo = geo
        for step, src, dst, branch in BANDS:
            width = band_width(counts[STEPS[step][0]])
            if branch:
                self._branch(canvas, step, src, dst, width)
            else:
                self._straight(canvas, step, src, dst, width)
        for name, col, row in NODES:
            self._map(_x(col), _y(row))
            canvas.text(
                _x(col) + MAP_MM / 2,
                _y(row) + MAP_MM + GAP,
                name,
                fontsize=FONT,
                fontweight="bold",
                ha="center",
                va="top",
                color=INK,
            )
        self._legend(canvas)

    @staticmethod
    def _colours(step):
        return [hue(COUNTRY_HUES[c]) for c in STEPS[step][1]]

    def _step_label(self, canvas, x, y_top, step):
        canvas.text(
            x,
            y_top - 0.6,
            step,
            fontsize=FONT,
            fontweight="bold",
            ha="center",
            va="bottom",
            color=INK,
        )

    def _straight(self, canvas, step, src, dst, width):
        x0, x1 = _x(src) + MAP_MM, _x(dst)
        yc = BOT_Y + MAP_MM / 2
        colours = self._colours(step)
        seg = (x1 - x0) / len(colours)
        for i, colour in enumerate(colours):
            canvas.add_patch(
                Rectangle(
                    (x0 + i * seg, yc - width / 2),
                    seg,
                    width,
                    facecolor=colour,
                    edgecolor="none",
                    zorder=1,
                )
            )
        self._step_label(canvas, (x0 + x1) / 2, yc - width / 2, step)

    def _branch(self, canvas, step, src, dst, width):
        """A band rising from the top of the source map, bending right into the target map's left side."""
        x = _x(src) + MAP_MM / 2  # centre line of the rising part
        x1 = _x(dst)
        yc = TOP_Y + MAP_MM / 2  # centre line of the horizontal part
        r = ELBOW + width / 2  # bend radius of the centre line
        cx, cy = x + r, yc + r  # centre of the bend
        r_out, r_in = r + width / 2, r - width / 2
        theta = np.linspace(np.pi, 1.5 * np.pi, 24)  # left to top of the bend, y down
        outer = np.c_[cx + r_out * np.cos(theta), cy + r_out * np.sin(theta)]
        inner = np.c_[cx + r_in * np.cos(theta), cy + r_in * np.sin(theta)][::-1]
        pts = np.vstack(
            [
                [[x - width / 2, BOT_Y]],
                outer,
                [[x1, yc - width / 2], [x1, yc + width / 2]],
                inner,
                [[x + width / 2, BOT_Y]],
                [[x - width / 2, BOT_Y]],
            ]
        )
        codes = [Path.MOVETO] + [Path.LINETO] * (len(pts) - 2) + [Path.CLOSEPOLY]
        canvas.add_patch(
            PathPatch(
                Path(pts, codes),
                facecolor=self._colours(step)[0],
                edgecolor="none",
                zorder=1,
            )
        )
        self._step_label(canvas, (cx + x1) / 2, yc - width / 2, step)

    def _map(self, x, y):
        """A blank map: white, country borders solid, province borders dashed, thin frame."""
        geo = self._geo
        nr, nc = geo["shape"]
        ax = self.fig.add_axes(
            [
                x / WIDTH_MM,
                1 - (y + MAP_MM) / HEIGHT_MM,
                MAP_MM / WIDTH_MM,
                MAP_MM / HEIGHT_MM,
            ]
        )
        ax.set_xlim(0, nc)
        ax.set_ylim(nr, 0)
        ax.axis("off")
        ax.add_patch(
            Rectangle((0, 0), nc, nr, facecolor="white", edgecolor="none", zorder=0)
        )
        for kind, lw, style in (
            ("province", PROVINCE_LW, (0, PROVINCE_DASH)),
            ("country", COUNTRY_LW, "solid"),
        ):
            paths = [
                np.asarray(p)
                for b in geo["borders"]
                if b["kind"] == kind
                for p in b["paths"]
            ]
            ax.add_collection(
                LineCollection(
                    paths,
                    colors=INK,
                    linewidths=lw,
                    linestyles=style,
                    capstyle="round",
                    joinstyle="round",
                    zorder=2 if kind == "province" else 3,
                )
            )
        ax.add_patch(
            Rectangle(
                (0, 0),
                nc,
                nr,
                fill=False,
                edgecolor=INK,
                linewidth=FRAME_LW,
                zorder=4,
            )
        )

    def _legend(self, canvas):
        """Top-left: per step, its label, a colour chip and its model ids."""
        chip = 1.5  # mm
        y = TOP_Y
        for step, (_, _, models) in STEPS.items():
            canvas.text(
                EDGE,
                y,
                step,
                fontsize=FONT,
                fontweight="bold",
                ha="left",
                va="top",
                color=INK,
            )
            colours = self._colours(step)
            for i, colour in enumerate(colours):
                canvas.add_patch(
                    Rectangle(
                        (EDGE + 2.4 + i * chip / len(colours), y + 0.15),
                        chip / len(colours),
                        chip,
                        facecolor=colour,
                        edgecolor="none",
                    )
                )
            ids = models.split()
            n_lines = -(-len(ids) // LEGEND_IDS_PER_LINE)
            per = -(-len(ids) // n_lines)  # balance the lines: 10 ids -> 5 + 5
            for i in range(0, len(ids), per):
                canvas.text(
                    EDGE + LEGEND_INDENT,
                    y,
                    " ".join(ids[i : i + per]),
                    fontsize=FONT,
                    ha="left",
                    va="top",
                    color=INK,
                )
                y += LINE
