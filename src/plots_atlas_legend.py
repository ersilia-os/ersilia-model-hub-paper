"""Step 20 figure — the atlas legend panel: a numbered miniature of the map and the key.

Reads the geography written by step 22 (``22_geography.json``). The panel is 2 x 3 cells (60 x 90 mm,
one third of the 180 mm page width, portrait). Colours are those of the base map: one hue per country
(``plots_atlas.category_colors``), the pale tint per province. Every territory carries a number, on the
miniature and in its key chip, so the two can be matched without relying on colour alone.
"""

import numpy as np
from matplotlib import patheffects
from matplotlib.collections import PolyCollection
from matplotlib.patches import Rectangle
from scipy.ndimage import distance_transform_edt, label

from plotting_base import BasePlot
from plots_atlas_terrain import INK, draw_sheet, pale

#: Panel size in mm (2 x 3 cells of 30 mm); drawing coordinates are millimetres, y pointing down.
WIDTH_MM = 60.0
HEIGHT_MM = 90.0
PAD = 1.2
MAP_MM = 55.925  # the miniature is a square of this side, centred; its bottom is level with the top of the 15-map panel's third row (user, 2026-12-08)
KEY_TOP = 59.5  # fixed, so the key still ends level with the 15-map colour key
FRAME_LW = 0.6  # pt, the one border of the miniature
FONT = 5.0  # pt, the house annotation size (stylia FONTSIZE_SMALL)
NUM_FONT = 5.0  # pt, province numbers on the miniature and in the key chips

#: Left and right key columns, countries in map order. Lines per column: 13 and 14.
KEY_COLUMNS = (
    (
        "Antibacterial",
        "Antibiotic classes",
        "Antifungal",
        "Antiparasitic",
        "Bacterial permeability and accumulation",
    ),
    ("ADMET", "Drug-likeness and synthesis", "Chemical space"),
)

#: Legend wording where the map's own short name is still too long for a 29 mm column.
LEGEND_NAMES = {
    "Bacterial permeability and accumulation": "Permeability",
    "Drug-likeness and synthesis": "Drug-likeness",
    "Absorption, solubility and distribution": "Absorption and solubility",
    "Entry and efflux (Gram-negative)": "Entry and efflux",
    "Ersilia reference library": "Reference library",
    "Medicinal chemistry (ChEMBL)": "ChEMBL",
}


def _name(text):
    return LEGEND_NAMES.get(text, text)


def _is_single(provs):
    """A country that is a single territory (no province, or one province of its own name)."""
    return len(provs) == 1 and (not provs[0][1] or provs[0][1] == provs[0][0])


class AtlasLegendPlot(BasePlot):
    """Numbered miniature map with tile outlines, and the country / province key."""

    def __init__(self, geo, colors, ax=None, cells=(3, 2)):
        BasePlot.__init__(self, ax=ax, cells=cells)
        self.name = "23_atlas_legend"
        self.is_available = bool(geo)
        # One drawing canvas in millimetres over the whole figure.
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
        self._geo = {**geo, "names": []}  # the legend names the territories itself
        self._colors = colors
        self._number = self._assign_numbers()
        self._miniature()
        self._key(canvas)

    def _assign_numbers(self):
        """Number every territory (a province, or a country that is one territory) in key order, from 1."""
        keys = [tuple(k) for k in self._geo["provinces"]]
        number = {}
        for countries in KEY_COLUMNS:
            for country in countries:
                for k in (k for k in keys if k[0] == country):
                    number[k] = len(number) + 1
        return number

    def _inset(self, x, y, side):
        """Axes of ``side`` mm with its top-left corner at ``(x, y)`` mm."""
        return self.fig.add_axes(
            [
                x / WIDTH_MM,
                1 - (y + side) / HEIGHT_MM,
                side / WIDTH_MM,
                side / HEIGHT_MM,
            ]
        )

    def _miniature(self):
        ax = self._inset((WIDTH_MM - MAP_MM) / 2, PAD, MAP_MM)
        draw_sheet(
            ax,
            self._geo,
            tint=self._colors,
            tiles=True,
            border={"cty_casing": 0.2, "prov_casing_lw": 1.2},
        )
        # The sheet's ruler frame is three nested lines; the panel needs one, at the map's edge.
        for patch in list(ax.patches):
            if patch.get_zorder() in (9, 9.5):
                patch.remove()
        nr, nc = self._geo["shape"]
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
        # Chemical space cells (the SOM lattices) are tiles too; they are kept apart from the endpoint tiles.
        cells = [np.asarray(p) for p in self._geo["tiles"].get("lattice_polys", [])]
        ax.add_collection(
            PolyCollection(
                cells,
                facecolors="none",
                edgecolors=(1, 1, 1, 0.6),
                linewidths=0.35,
                zorder=2.6,
            )
        )
        # Province numbers, at the point of each territory farthest from its borders (its largest piece).
        lab = self._geo["label_province"]
        px_cell = lab.shape[1] / nc
        halo = [patheffects.withStroke(linewidth=1.6, foreground="white", alpha=0.9)]
        for i, k in enumerate(self._geo["provinces"]):
            mask = lab == i
            pieces, n_pieces = label(mask)
            if n_pieces > 1:
                mask = pieces == 1 + np.bincount(pieces.ravel())[1:].argmax()
            dist = distance_transform_edt(np.pad(mask, 1))[1:-1, 1:-1]
            iy, ix = np.unravel_index(dist.argmax(), dist.shape)
            text = str(self._number[tuple(k)])
            half_w = (
                0.4 * len(text) + 0.2
            )  # cells; keeps a number in a corner strip inside the frame
            ax.text(
                float(np.clip((ix + 0.5) / px_cell, half_w, nc - half_w)),
                float(np.clip((iy + 0.5) / px_cell, 0.7, nr - 0.7)),
                text,
                fontsize=NUM_FONT,
                fontweight="bold",
                ha="center",
                va="center",
                path_effects=halo,
                zorder=8,
            )

    def _key(self, canvas):
        """Key in three aligned columns: number (right-aligned), colour chip, name.

        A country is a bold title-case name on its solid hue chip; its provinces follow on pale dashed
        chips. A country that is one territory carries its number in the same number column.
        """
        keys = [tuple(k) for k in self._geo["provinces"]]
        col_w = (WIDTH_MM - 2 * PAD) / 2
        num_right = 2.1  # mm from the column start: right edge of the number column
        chip_x, chip_w, chip_h = 2.7, 2.3, 1.55
        name_x = chip_x + chip_w + 0.8
        pitch = 1.95

        def row(x, y, number, colour, text, style):
            if number is not None:
                canvas.text(
                    x + num_right,
                    y,
                    str(number),
                    fontsize=NUM_FONT,
                    ha="right",
                    va="center_baseline",
                )
            canvas.add_patch(
                Rectangle(
                    (x + chip_x, y - chip_h / 2),
                    chip_w,
                    chip_h,
                    facecolor=colour,
                    edgecolor=INK,
                    linewidth=0.3,
                    linestyle=(0, (1.6, 1.0)) if style == "province" else "-",
                )
            )
            canvas.text(
                x + name_x,
                y,
                text,
                fontsize=FONT,
                fontweight="bold" if style == "country" else "normal",
                ha="left",
                va="center_baseline",
            )

        for ci, countries in enumerate(KEY_COLUMNS):
            x = PAD + ci * col_w
            y = KEY_TOP + 0.9
            for country in countries:
                provs = [k for k in keys if k[0] == country]
                single = _is_single(provs)
                row(
                    x,
                    y,
                    self._number[provs[0]] if single else None,
                    self._colors[provs[0]],
                    _name(country),
                    "country",
                )
                y += pitch
                if not single:
                    for k in provs:
                        row(
                            x,
                            y,
                            self._number[k],
                            pale(self._colors[k]),
                            _name(k[1]),
                            "province",
                        )
                        y += pitch
                y += 0.35
