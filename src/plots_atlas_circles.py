"""Endpoints atlas, circle maps — one circle per tile on the white atlas geography.

Step 28 (the MolPort pipeline, Fig. 4c) uses ``tile_anchors`` from here; the circle-map drawing itself was used by
the former step 33 (removed 2026-12-27, it fed no figure) and is kept for reuse.

The sheet is the geography of the terrain maps (``draw_sheet`` with no tint: white land, borders, category
stripes and names). Each tile with a value gets one circle placed on the tile. Colour: a cool-warm palette (cobalt, white at 0.5,
crimson), so cool means below the library median and warm above. Diameter: proportional to the distance from 0.5,
so area grows with its square and the extremes stand out (user decision 2026-12-08; it was area proportional to the
distance until then). Fixed scale (``CIRCLE_MAX_DIAMETER`` at 0 or 1), so maps compare directly and tiles where the
set is typical shrink to dots.
"""

import numpy as np
from matplotlib.collections import PatchCollection
from matplotlib.patches import Circle, Rectangle

from plots_atlas_terrain import INK, draw_sheet, sheet_cells
from plotting_base import BasePlot
from plotting_utils import diverging_cmap

#: Cool-warm palette, centred on 0.5 (the median of the library the values were scaled over).
CIRCLE_CMAP = diverging_cmap(low="cobalt", mid="white", high="crimson")
#: Circle diameter, in atlas cells (about 4.5 mm each on the 180 mm page), of a value at 0 or 1.
CIRCLE_MAX_DIAMETER = 1.6
#: Distances from 0.5 shown in the size key.
SIZE_KEY_STEPS = (0.05, 0.15, 0.3, 0.5)
KEY_LW = 0.4  # pt, outline of the key: colour bar frame and size circles


def circle_diameter(value):
    """Diameter (cells) proportional to ``|value - 0.5|``, so the extremes stand out; 0.5 gives no circle."""
    d = np.clip(np.abs(np.asarray(value, dtype=float) - 0.5), 0.0, 0.5)
    return CIRCLE_MAX_DIAMETER * d / 0.5


def tile_anchors(geo):
    """A point inside every endpoint tile, as close as possible to the tile's centroid.

    The centre of a tile's power-diagram site can fall outside a non-convex tile, so the anchor is the tile
    pixel nearest to the centroid of the tile's pixels.

    Parameters
    ----------
    geo : dict
        From :func:`atlas_geography.atlas_geography`.

    Returns
    -------
    dict
        ``{tile name: (x, y)}`` in cell units.
    """
    label, res, names = geo["label_tile"], geo["res"], geo["tile_names"]
    anchors = {}
    ys, xs = np.nonzero(label >= 0)
    lab = label[ys, xs]
    order = np.argsort(lab, kind="stable")
    ys, xs, lab = ys[order], xs[order], lab[order]
    bounds = np.searchsorted(lab, np.arange(len(names) + 1))
    for i, name in enumerate(names):
        if name.startswith("chem:"):
            continue
        a, b = bounds[i], bounds[i + 1]
        if a == b:
            continue
        px = np.stack([xs[a:b], ys[a:b]], axis=1).astype(float)
        j = np.argmin(((px - px.mean(axis=0)) ** 2).sum(axis=1))
        anchors[name] = tuple((px[j] + 0.5) / res)
    return anchors


class CircleMapPlot(BasePlot):
    """Tile values as circles on the white atlas sheet."""

    def __init__(self, geo, values, name, colors=None, ax=None, cells=None):
        """
        Parameters
        ----------
        geo : dict
            The atlas geography.
        values : dict
            ``{tile name: value in [0, 1]}``; tiles not in it get no circle. Values outside [0, 1] take the
            end colours and the largest size.
        name : str
            File name of the figure.
        colors : dict, optional
            ``{(country, province): colour}`` for the category stripes along country borders.
        """
        if cells is None:
            cells = sheet_cells(geo)
        BasePlot.__init__(self, ax=ax, cells=cells)
        self.name = name
        draw_sheet(self.ax, geo, tint=None, colors=colors)
        anchors = tile_anchors(geo)
        shown = [t for t in values if t in anchors and np.isfinite(values[t])]
        v = np.array([values[t] for t in shown], dtype=float)
        sizes = circle_diameter(v)
        patches = [Circle(anchors[t], r / 2) for t, r in zip(shown, sizes)]
        fill = CIRCLE_CMAP(np.clip(v, 0.0, 1.0))
        self.ax.add_collection(
            PatchCollection(
                patches, facecolors=fill, edgecolors=INK, linewidths=0.3, zorder=5
            )
        )


class CircleKeyPlot(BasePlot):
    """Key of the circle maps: the cool-warm colour bar (0 to 1) above circles of the size-key distances."""

    def __init__(self, name, geo, ax=None, cells=(1, 4)):
        BasePlot.__init__(self, ax=ax, cells=cells)
        self.name = name
        ax = self.ax
        # Same circle scale as the map: the size of one map cell in mm.
        _, nc = geo["shape"]
        map_w_mm = sheet_cells(geo)[1] * 30.0
        cell_mm = map_w_mm / (nc + 1.0)
        ax.imshow(
            CIRCLE_CMAP(np.linspace(0, 1, 256))[None, :, :3],
            aspect="auto",
            extent=(0, 0.45, 0.62, 0.82),
        )
        # Frame the colour bar with the same line as the size circles beside it.
        ax.add_patch(
            Rectangle(
                (0, 0.62),
                0.45,
                0.2,
                fill=False,
                edgecolor=INK,
                linewidth=KEY_LW,
                zorder=3,
            )
        )
        for x, label in ((0, "0"), (0.225, "0.5"), (0.45, "1")):
            ax.text(x, 0.55, label, ha="center", va="top", fontsize=6, color=INK)
        ax.text(
            0.225, 0.92, "Mean value", ha="center", va="bottom", fontsize=6, color=INK
        )
        # Scatter markers are sized in points, so they stay round whatever the axes aspect.
        xs = np.linspace(0.6, 0.95, len(SIZE_KEY_STEPS))
        diam_pt = (
            circle_diameter(0.5 + np.array(SIZE_KEY_STEPS)) * cell_mm / 25.4 * 72.0
        )
        ax.scatter(
            xs,
            np.full(len(xs), 0.72),
            s=diam_pt**2,
            facecolors="none",
            edgecolors=INK,
            linewidths=KEY_LW,
        )
        for x, d in zip(xs, SIZE_KEY_STEPS):
            ax.text(x, 0.55, f"{d:g}", ha="center", va="top", fontsize=6, color=INK)
        ax.text(
            0.775,
            0.92,
            "Distance from 0.5",
            ha="center",
            va="bottom",
            fontsize=6,
            color=INK,
        )
        ax.set_xlim(0, 1)
        ax.set_ylim(0.3, 1.0)
        ax.axis("off")
