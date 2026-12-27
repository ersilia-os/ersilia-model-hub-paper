"""Step 22 figures — the endpoints atlas drawn as a map: winding territories, borders, names, frame.

Reads the geography built by ``atlas_geography.build_geography`` (fine territory rasters, border
polylines, name placements). The base map tints each territory with its pale category colour; the
terrain of a molecule is drawn over the same geography by the molecule maps (added in a later pass).

Map conventions (after the molecular-map session): countries have a white casing and a dark dash-dot
line, provinces a fine dotted line; names in bold title case (countries) and italic letterspaced
(provinces) set along each territory's main axis; cells holding no endpoint are hatched paper; a
double neat line with graticule ticks closes the sheet.
"""

import numpy as np
from matplotlib import patheffects
from matplotlib.collections import LineCollection
from matplotlib.colors import to_rgb
from matplotlib.patches import PathPatch, Rectangle
from matplotlib.path import Path

from plotting_base import BasePlot
from plotting_colors import (
    ATLAS_CONTOUR,
    ATLAS_CONTOUR_MID,
    ATLAS_HATCH,
    ATLAS_INK,
    ATLAS_PAPER,
)

PAPER = ATLAS_PAPER
HATCH = ATLAS_HATCH
INK = ATLAS_INK  # stylia black: borders, names, frame (the paper's text colour)
PROVINCE_FIT_FONT = 3.6  # pt: smallest province name that fits inside its territory
PROVINCE_MIN_FONT = (
    3.2  # pt: floor when nothing fits (the name then spills over the borders)
)
MARGIN = 0.5  # sheet margin around the grid, in cells


# White casing under the borders: province width in points, country width in cells (scales with the figure).
BORDER_DEFAULT = {
    "prov_casing_lw": 1.6,
    "prov_lw": 0.5,
    "prov_casing_alpha": 1.0,
    "cty_casing": 0.24,
    "cty_casing_alpha": 1.0,
    "cty_white_only": False,  # True: the casing is the whole country border (a plain white line)
}


def pale(colour, amount=0.68):
    """Blend ``colour`` towards white by ``amount`` (0 = unchanged, 1 = white)."""
    return tuple(c + (1.0 - c) * amount for c in to_rgb(colour))


def sheet_cells(geo, cols=None):
    """Figure footprint ``(rows, cols)`` in 3 cm cells for a sheet, keeping each atlas cell square.

    ``cols`` defaults to 4 for the 13-column endpoint sheet and to the full page width (6) for a
    wider sheet that also holds the Chemical space country.
    """
    nr, nc = geo["shape"]
    if cols is None:
        cols = 4 if nc <= 14 else 6
    return (int(round(cols * (nr + 2 * MARGIN) / (nc + 2 * MARGIN))), cols)


def draw_sheet(ax, geo, tint=None, colors=None, tiles=False, border=None):
    """Draw hatched paper, optional territory tint, borders, names and the map-sheet frame.

    Parameters
    ----------
    ax : matplotlib Axes
        Axis to draw on; its limits and aspect are set here.
    geo : dict
        From :func:`atlas_geography.build_geography`.
    tint : dict or None
        ``{(country, province): colour}``; when given, territories are filled with the pale colour.
    colors : dict or None
        Same mapping, used only for the category stripes along country borders when ``tint`` is
        None (the terrain maps); ``tint`` itself is used when given.
    tiles : bool
        Draw the irregular endpoint tiles (``geo["tiles"]``) as thin white outlines over the terrain.
    border : dict or None
        Overrides of ``BORDER_DEFAULT`` (white casing under province and country borders); None keeps the
        look of the base map.
    """
    b_ = {**BORDER_DEFAULT, **(border or {})}
    nr, nc = geo["shape"]
    m = MARGIN
    ax.set_xlim(-m, nc + m)
    ax.set_ylim(nr + m, -m)
    ax.set_aspect("equal")
    ax.axis("off")
    ax.add_patch(
        Rectangle(
            (-m, -m),
            nc + 2 * m,
            nr + 2 * m,
            facecolor="white",
            edgecolor="none",
            zorder=0,
        )
    )

    if tint is not None:
        table = np.array([pale(tint[k]) for k in geo["provinces"]])
        ax.imshow(
            table[geo["label_province"]],
            extent=(0, nc, nr, 0),
            interpolation="nearest",
            zorder=1,
        )
    if tiles and "tiles" in geo:
        from matplotlib.collections import PolyCollection

        ax.add_collection(
            PolyCollection(
                [np.asarray(p) for p in geo["tiles"]["polys"]],
                facecolors="none",
                edgecolors=(1, 1, 1, 0.42),
                linewidths=0.35,
                zorder=2.6,
            )
        )
    prov = [
        np.asarray(p)
        for b in geo["borders"]
        if b["kind"] == "province"
        for p in b["paths"]
    ]
    cty = [
        np.asarray(p)
        for b in geo["borders"]
        if b["kind"] == "country"
        for p in b["paths"]
    ]
    # Province borders: fine dotted line on a light casing.
    ax.add_collection(
        LineCollection(
            prov,
            colors=(1, 1, 1, b_["prov_casing_alpha"]),
            linewidths=b_["prov_casing_lw"],
            zorder=3,
            capstyle="round",
        )
    )
    ax.add_collection(
        LineCollection(
            prov,
            colors=INK,
            linewidths=b_["prov_lw"],
            linestyles=(0, (0.6, 2.2)),
            zorder=4,
            capstyle="round",
        )
    )
    # Country borders: white casing, a crisp stripe in each side's category colour, then the dark
    # dash-dot line on top. Widths are in cells so they scale with the figure.
    cell = ax.figure.get_figwidth() * 72.0 / (nc + 2 * m)  # points per cell
    ax.add_collection(
        LineCollection(
            cty,
            colors=(1, 1, 1, b_["cty_casing_alpha"]),
            linewidths=b_["cty_casing"] * cell,
            zorder=5,
            capstyle="round",
        )
    )
    src = tint if tint is not None else colors
    if src is not None and not b_["cty_white_only"]:
        country_colour = {}
        for ci, cname in enumerate(geo["countries"]):
            first = next(k for k in geo["provinces"] if k[0] == cname)
            country_colour[ci] = src[tuple(first)]
        lines, cols = [], []
        for b in geo["borders"]:
            if b["kind"] != "country":
                continue
            for side, ci in (("stripe_a", b["a"]), ("stripe_b", b["b"])):
                for p in b.get(side, []):
                    lines.append(np.asarray(p))
                    cols.append(country_colour[ci])
        ax.add_collection(
            LineCollection(
                lines, colors=cols, linewidths=0.055 * cell, zorder=5.5, capstyle="butt"
            )
        )
    if not b_["cty_white_only"]:
        ax.add_collection(
            LineCollection(
                cty,
                colors=INK,
                linewidths=0.05 * cell,
                linestyles=(0, (5, 1.6, 1, 1.6)),
                zorder=6,
            )
        )

    # Cells without an endpoint: an irregular hatched sea with a coastline, above the terrain and
    # the borders so nothing is drawn in the water.
    for ring in geo.get("sea", []):
        path = Path(np.asarray(ring))
        ax.add_patch(
            PathPatch(
                path,
                facecolor=PAPER,
                edgecolor=HATCH,
                hatch="////",
                linewidth=0,
                zorder=6.5,
            )
        )
        ax.add_patch(
            PathPatch(path, facecolor="none", edgecolor=INK, linewidth=0.7, zorder=6.6)
        )

    ppc = ax.figure.get_figwidth() * 72.0 / (nc + 2 * m)  # points per cell
    halo = [patheffects.withStroke(linewidth=2.2, foreground="white", alpha=0.9)]
    for nm in geo["names"]:
        if nm["kind"] == "country":
            sep = " "
            text = sep.join(nm["text"].upper())
            size = 0.8 * nm["length"] * ppc / (len(nm["text"]) * 0.95)
            words = nm["text"].upper().split()
            if size < 4.5 and len(words) > 1:
                # A small country whose name does not fit on one line at the smallest size (Antibiotic classes
                # after the 2026-12-15 weights): two letterspaced lines, so the name stays inside its territory.
                cut = len(words) // 2
                lines = (" ".join(words[:cut]), " ".join(words[cut:]))
                text = "\n".join(sep.join(line) for line in lines)
                size = 0.8 * nm["length"] * ppc / (max(map(len, lines)) * 0.95)
            fs = float(np.clip(size, 4.5, 9.0))
            ax.text(
                nm["x"],
                nm["y"],
                text,
                ha="center",
                va="center",
                rotation=nm["angle"],
                fontsize=fs,
                fontweight="bold",
                path_effects=halo,
                zorder=8,
            )
        else:
            # Letterspaced on one line when the territory is long enough; otherwise plain text, then plain text on
            # two lines, so that no province goes without a name. The font never goes below PROVINCE_MIN_FONT.
            name = nm["text"]
            words = name.split()
            variants = [
                ("\u200a".join(name), len(name) * 0.7),
                (name, len(name) * 0.55),
            ]
            if len(words) > 1:
                cut = min(
                    range(1, len(words)),
                    key=lambda j: abs(
                        len(" ".join(words[:j])) - len(" ".join(words[j:]))
                    ),
                )
                lines = (" ".join(words[:cut]), " ".join(words[cut:]))
                variants.append(("\n".join(lines), max(map(len, lines)) * 0.55))
            fs, text = 0.0, variants[0][0]
            for cand, width in variants:
                size = 0.75 * nm["length"] * ppc / width
                if size >= PROVINCE_FIT_FONT:
                    fs, text = size, cand
                    break
                if size > fs:
                    fs, text = size, cand
            fs = float(np.clip(fs, PROVINCE_MIN_FONT, 6.2))
            ax.text(
                nm["x"],
                nm["y"],
                text,
                ha="center",
                va="center",
                rotation=nm["angle"],
                fontsize=fs,
                fontstyle="italic",
                linespacing=0.95,
                path_effects=halo,
                zorder=7,
            )

    # Map-sheet frame: a thin inner neatline, an alternating ruler band (one cell per bar) and a
    # heavier outer line, as on a printed sheet.
    band = 0.07
    for t in range(max(nr, nc)):
        if t % 2:
            continue
        rects = []
        if t < nc:
            rects += [(t, -band, 1, band), (t, nr, 1, band)]
        if t < nr:
            rects += [(-band, t, band, 1), (nc, t, band, 1)]
        for rect in rects:
            ax.add_patch(
                Rectangle(
                    rect[:2],
                    rect[2],
                    rect[3],
                    facecolor=INK,
                    edgecolor="none",
                    zorder=9,
                )
            )
    for off, lw in ((0.0, 0.4), (band, 0.4), (m, 0.9)):
        ax.add_patch(
            Rectangle(
                (-off, -off),
                nc + 2 * off,
                nr + 2 * off,
                fill=False,
                edgecolor=INK,
                linewidth=lw,
                zorder=9.5,
            )
        )


class BaseMapPlot(BasePlot):
    """The atlas geography on its own: tinted territories, borders, names, frame."""

    def __init__(self, geo, tint, ax=None, cells=None):
        if cells is None:
            cells = sheet_cells(geo)
        BasePlot.__init__(self, ax=ax, cells=cells)
        self.name = "22_basemap"
        draw_sheet(self.ax, geo, tint)


#: Contour hierarchy on the stretched field: thin every 2.5%, index every 10%, bold at 50%.
CONTOUR_STEP = 0.025
INDEX_STEP = 0.10
#: Extra thin lines on the summits (user, 2026-12-15): every 0.005 above 0.92, so the pale top keeps its relief.
SUMMIT_FROM = 0.92
SUMMIT_STEP = 0.005
# Contour lines are rasterised into the PDF at the save resolution (600 dpi; user, 2026-12-27): at 0.05-0.22 pt they are
# thinner than a screen pixel, and PDF viewers draw such lines one pixel wide, so the ~50 levels per map darkened the
# vector copy of the maps. Rasterised, the PDF looks like the PNG; borders, labels and keys stay vector.
RASTER_CONTOURS = True


def draw_terrain(ax, t, rgb, shape, flat=False, line_scale=1.0):
    """Draw the lit terrain and its contour hierarchy under the territory borders.

    With ``flat`` the colours are drawn as they are (nearest-pixel, no contours): each tile keeps its own colour.

    Parameters
    ----------
    t : numpy.ndarray
        Stretched field in (0, 1), shape ``(rows*res, cols*res)``.
    rgb : numpy.ndarray
        Lit colours from ``atlas_terrain.relief_rgb``.
    shape : tuple of int
        ``(rows, cols)`` of the sheet in cells.
    line_scale : float
        Multiplier of the contour line widths, for maps drawn much smaller than a full sheet.
    """
    nr, nc = shape
    ax.imshow(
        rgb,
        extent=(0, nc, nr, 0),
        interpolation="nearest" if flat else "bilinear",
        zorder=1,
    )
    if flat:
        return
    ny, nx = t.shape
    xs = (np.arange(nx) + 0.5) / nx * nc
    ys = (np.arange(ny) + 0.5) / ny * nr
    thin = np.arange(CONTOUR_STEP, 1.0, CONTOUR_STEP)
    summit = [
        v
        for v in np.arange(SUMMIT_FROM + SUMMIT_STEP, 1.0, SUMMIT_STEP)
        if not np.isclose(v / CONTOUR_STEP, round(v / CONTOUR_STEP))
    ]
    thin = np.sort(np.concatenate([thin, summit]))
    index = np.arange(INDEX_STEP, 1.0, INDEX_STEP)
    ax.contour(
        xs,
        ys,
        t,
        levels=thin,
        colors=ATLAS_CONTOUR,
        linewidths=0.12 * line_scale,
        alpha=0.30,
        zorder=2,
        rasterized=RASTER_CONTOURS,
    )
    ax.contour(
        xs,
        ys,
        t,
        levels=index,
        colors=ATLAS_CONTOUR,
        linewidths=0.28 * line_scale,
        alpha=0.55,
        zorder=2,
        rasterized=RASTER_CONTOURS,
    )
    ax.contour(
        xs,
        ys,
        t,
        levels=[0.5],
        colors=ATLAS_CONTOUR_MID,
        linewidths=0.55 * line_scale,
        alpha=0.85,
        zorder=2,
        rasterized=RASTER_CONTOURS,
    )


class TerrainMapPlot(BasePlot):
    """One molecule's terrain on the atlas geography."""

    def __init__(
        self,
        geo,
        t,
        rgb,
        name,
        colors=None,
        tiles=False,
        ax=None,
        cells=None,
        border=None,
        flat=False,
    ):
        if cells is None:
            cells = sheet_cells(geo)
        BasePlot.__init__(self, ax=ax, cells=cells)
        self.name = name
        draw_sheet(self.ax, geo, tint=None, colors=colors, tiles=tiles, border=border)
        draw_terrain(self.ax, t, rgb, geo["shape"], flat=flat)


class TerrainKeyPlot(BasePlot):
    """Colour key: the terrain palette from low to high."""

    def __init__(self, low, high, name, ax=None, cells=(1, 4)):
        BasePlot.__init__(self, ax=ax, cells=cells)
        self.name = name
        from atlas_terrain import TERRAIN_CMAP

        self.ax.imshow(
            TERRAIN_CMAP(np.linspace(0, 1, 256))[None, :, :3],
            aspect="auto",
            extent=(0, 1, 0, 1),
        )
        self.ax.set_yticks([])
        self.ax.set_xticks([0.0, 1.0])
        self.ax.set_xticklabels([low, high])
