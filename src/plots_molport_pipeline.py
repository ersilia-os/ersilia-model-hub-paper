"""MolPort selection pipeline: blank atlas maps joined by bands, one band per filtering step.

The panel is 2 x 6 cells (180 x 60 mm, the full page width under the legend and the fifteen-map panel). Each
dataset of the step 26 selection tree is a blank 21.6 mm atlas map (the size of the maps in the fifteen-map
panel): country borders solid, province borders dashed. Bands join the maps, one per step, F1 to F6. A band's
width follows the number of compounds the step keeps, on a log scale; its colour is the atlas country of the
step's models. The top-left corner lists the models of each step.

On each map, one dot per atlas tile that holds a column the pipeline filters on (step 26), placed at the tile's
anchor (as in the step 33 circle maps). A dot's value is the dataset's mean MolPort percentile of the tile's
pipeline columns, turned so that high is favourable: at 0.5 (MolPort's own level) the dot is small and white;
towards 1 it grows and turns green, towards 0 it grows and turns red.
"""

import math

import numpy as np
import stylia
from matplotlib.collections import LineCollection, PatchCollection
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.patches import Circle, PathPatch, Rectangle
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
BOT_Y = 28.0  # mm, top of the main row (raised from 31.4 to free a strip for the colour key)
FONT = (
    stylia.FONTSIZE_SMALL
)  # pt: every text of the panel (5 pt in stylia's print format)
LINE = 2.15  # mm between text lines
GAP = 0.9  # mm between a map and its name
MM_PER_DECADE = 1.3  # band width, mm per log10 of compounds kept
ELBOW = 2.6  # mm, inner radius of a branch's bend
FRAME_LW = 0.4  # pt, map frame (as in the fifteen-map panel)
COUNTRY_LW = 0.45  # pt
PROVINCE_LW = 0.26  # pt
#: Province fills: very light greys (stylia silver, lightened), neighbours never share one (user, 2026-12-08).
PROVINCE_GREYS = tuple(hue("silver", lighten=x) for x in (0.04, 0.08, 0.12, 0.16))
DOT_MIN_MM = 0.3  # dot diameter at 0.5 (MolPort's level)
DOT_MAX_MM = 2.5  # dot diameter at 0 or 1 (raised from 1.6, user 2026-12-08)
#: Models whose columns share one dot, at the mean anchor of their tiles: the 38 eos19mt antibiotic classes,
#: one small tile each, would crowd one corner of the map (user, 2026-12-08).
DOT_MERGE_MODELS = ("eos19mt",)
DOT_EDGE_LW = 0.15  # pt, ink outline so that white dots show on the white map
#: Favourable-value colours: red (0) -> white (0.5) -> green (1).
DOT_CMAP = LinearSegmentedColormap.from_list(
    "molport_dots", [hue("crimson"), "white", hue("lime")]
)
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
#: Maps: (name, column, row, dataset); row 0 is the branch row on top.
NODES = (
    ("MolPort", 0, 1, "molport_data"),
    ("Screening set", 1, 1, "molport_a"),
    ("Gram-negative", 2, 1, "molport_ac"),
    ("Novel", 3, 1, "molport_acd"),
    ("Narrow spectrum", 4, 1, "molport_acde"),
    ("Malaria", 2, 0, "molport_ab"),
    ("Broad spectrum", 4, 0, "molport_acdf"),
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
SCALE_W_MM = 80.0  # length of the dot colour key, centred under the pipeline; its height is the dot diameter
SCALE_TICKS = (0, 25, 50, 75, 100)  # labelled ticks of the colour key
SCALE_MINOR_TICKS = (10, 20, 30, 40, 60, 70, 80, 90)
SCALE_BOTTOM = 56.9  # mm, flat bottom of the colour key (labels below it)
DOT_EXPONENT = 2.0  # dot diameter grows with the distance from 0.5 to this power: concave key (user, 2026-12-08)
#: Step legend (top-left, text only): what each step keeps.
STEP_TEXT = {
    "F1": "Drug-like, no structural alerts, non-toxic",
    "F2": "Antiplasmodial (2 of 3 models)",
    "F3": "Gram-negative activity (any of 3 routes)",
    "F4": "Unlike known antibiotics",
    "F5": "No Gram-positive activity",
    "F6": "Also Gram-positive activity",
}
ID_MM = 8.0  # mm, width of one model id at FONT, with its space
ID_LINE = LINE  # mm between lines of model ids
ID_MAX = 3  # model ids shown per band; more become "+n"
WIDTH_KEY = (100, 10_000, 1_000_000)  # compounds shown in the band-width key
LEGEND_INDENT = 4.4  # mm, from the step label to the model ids


def band_width(compounds):
    """Band width in mm for a step that keeps ``compounds`` compounds (log scale)."""
    return MM_PER_DECADE * math.log10(compounds)


def favourable(value, direction, dataset):
    """Turn a mean percentile so that high is favourable for the step that uses the column.

    ``lower`` columns are flipped; ``range`` (molecular weight) and ``higher`` are kept. Gram-positive
    columns (``grampos``) are flipped on the narrow leaf, where low Gram-positive activity is wanted,
    and kept elsewhere.
    """
    flip = direction == "lower" or (
        direction == "grampos" and dataset == "molport_acde"
    )
    return 1.0 - value if flip else value


def flag_value(share, share_molport):
    """Favourable value of a binary filter from its flagged share, against MolPort's share.

    0.5 at MolPort's share; 1 when nothing is flagged, 0 when everything is (linear on each side).
    Every binary filter of the tree removes flagged compounds, so fewer flags is favourable.
    """
    if share_molport <= 0 or share_molport >= 1:
        return 0.5
    if share <= share_molport:
        return 1.0 - 0.5 * share / share_molport
    return 0.5 * (1.0 - share) / (1.0 - share_molport)


def tile_values(percentiles, members):
    """Per dataset, the mean favourable value of the pipeline columns in each atlas tile.

    Continuous columns use the mean MolPort percentile (:func:`favourable`); binary filters (a
    ``flag_share`` is given) use the flagged share against MolPort's (:func:`flag_value`). A merged
    model with a pooled row (a column not on the atlas, such as step 26's any-class row) takes its
    dot from that row alone.

    Parameters
    ----------
    percentiles : pandas.DataFrame
        Step 26's ``26_tree_percentiles.csv`` (dataset, column, direction, mean_percentile,
        flag_share).
    members : pandas.DataFrame
        Step 20's ``20_tile_members.csv`` (endpoint ``model:column``, tile).

    Returns
    -------
    dict
        ``{dataset: {tile: value}}``; the columns of ``DOT_MERGE_MODELS`` share one key, ``merged:<model>``.
    """
    df = _with_tiles(percentiles, members)
    merged = df["model"].isin(DOT_MERGE_MODELS)
    pooled = merged & df["tile"].isna()
    pooled_models = set(df.loc[pooled, "model"])
    df = df[~(merged & ~pooled & df["model"].isin(pooled_models))].copy()
    merged = df["model"].isin(DOT_MERGE_MODELS)
    df.loc[merged, "tile"] = "merged:" + df.loc[merged, "model"]
    if "flag_share" not in df:
        df["flag_share"] = np.nan
    base = (
        df[df["dataset"] == "molport_data"].set_index("column")["flag_share"].to_dict()
    )
    df["value"] = [
        favourable(v, d, ds) if np.isnan(f) else flag_value(f, base[c])
        for v, d, ds, f, c in zip(
            df["mean_percentile"],
            df["direction"],
            df["dataset"],
            df["flag_share"],
            df["column"],
        )
    ]
    means = df.groupby(["dataset", "tile"])["value"].mean()
    return {ds: grp.droplevel(0).to_dict() for ds, grp in means.groupby(level=0)}


def _with_tiles(percentiles, members):
    df = percentiles.copy()
    df["model"] = df["column"].str.split("_v").str[0]
    df["endpoint"] = df["column"].str.replace(r"_v\d+__", ":", regex=True)
    df = df.merge(members[["endpoint", "tile"]], on="endpoint", how="left")
    unplaced = df["tile"].isna() & ~df["model"].isin(DOT_MERGE_MODELS)
    missing = df.loc[unplaced, "column"].unique()
    if len(missing):
        raise ValueError(f"pipeline columns not on the atlas: {list(missing)}")
    return df


def merged_anchors(percentiles, members, anchors):
    """Anchor of each merged dot (``merged:<model>``): the mean anchor of the model's pipeline tiles."""
    df = _with_tiles(percentiles, members)
    out = {}
    for model in DOT_MERGE_MODELS:
        tiles = df.loc[df["model"] == model, "tile"].dropna().unique()
        pts = np.array([anchors[t] for t in tiles if t in anchors])
        if len(pts):
            out[f"merged:{model}"] = tuple(pts.mean(axis=0))
    return out


def province_fills(label):
    """A grey per province such that touching provinces differ (greedy colouring of the raster).

    Parameters
    ----------
    label : numpy.ndarray
        Province index per raster pixel, -1 outside the land.

    Returns
    -------
    numpy.ndarray
        RGB image of ``label``'s shape; white outside the land.
    """
    pairs = set()
    for a, b in ((label[:, :-1], label[:, 1:]), (label[:-1, :], label[1:, :])):
        diff = (a != b) & (a >= 0) & (b >= 0)
        pairs.update(zip(a[diff].tolist(), b[diff].tolist()))
    n = int(label.max()) + 1
    neighbours = {i: set() for i in range(n)}
    for a, b in pairs:
        neighbours[a].add(b)
        neighbours[b].add(a)
    shade = {}
    for i in sorted(range(n), key=lambda i: -len(neighbours[i])):
        used = {shade[j] for j in neighbours[i] if j in shade}
        free = [k for k in range(len(PROVINCE_GREYS)) if k not in used]
        shade[i] = free[i % len(free)] if free else i % len(PROVINCE_GREYS)
    table = np.array([PROVINCE_GREYS[shade[i]] for i in range(n)] + [(1.0, 1.0, 1.0)])
    return table[np.where(label >= 0, label, n)]


def dot_diameter(value):
    """Dot diameter in mm: grows with the distance from 0.5 to the power ``DOT_EXPONENT``."""
    d = np.clip(np.abs(np.asarray(value, dtype=float) - 0.5), 0.0, 0.5) / 0.5
    return DOT_MIN_MM + (DOT_MAX_MM - DOT_MIN_MM) * d**DOT_EXPONENT


def _x(col):
    return EDGE + col * PITCH


def _y(row):
    return TOP_Y if row == 0 else BOT_Y


class MolportPipelinePlot(BasePlot):
    """The step 26 selection tree as blank atlas maps joined by bands."""

    def __init__(self, geo, counts, anchors, values, ax=None, cells=(2, 6)):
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
        self._anchors = anchors
        self._fills = province_fills(np.asarray(geo["label_province"]))
        for step, src, dst, branch in BANDS:
            width = band_width(counts[STEPS[step][0]])
            if branch:
                self._branch(canvas, step, src, dst, width)
            else:
                self._straight(canvas, step, src, dst, width)
        for name, col, row, dataset in NODES:
            self._map(_x(col), _y(row), values.get(dataset, {}))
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
        # The step legend (_legend) is off for now (user, 2026-12-08); the dot scale takes the corner.
        self._scale(canvas)
        self._step_text(canvas)
        self._width_key(canvas)

    @staticmethod
    def _colours(step):
        return [hue(COUNTRY_HUES[c]) for c in STEPS[step][1]]

    def _model_ids(self, canvas, x, y_top, room, step):
        """The step's first ``ID_MAX`` model ids under its band (then "+n"), centred, as many per line as fit in ``room`` mm."""
        ids = STEPS[step][2].split()
        if len(ids) > ID_MAX:  # at most ID_MAX ids, then "+n" (user, 2026-12-08)
            ids = ids[:ID_MAX] + [f"+{len(ids) - ID_MAX}"]
        per = max(1, int((room - 1.0) // ID_MM))
        n_lines = -(-len(ids) // per)
        per = -(-len(ids) // n_lines)  # balance the lines
        for k, i in enumerate(range(0, len(ids), per)):
            canvas.text(
                x,
                y_top + 0.6 + k * ID_LINE,
                " ".join(ids[i : i + per]),
                fontsize=FONT,
                ha="center",
                va="top",
                color=INK,
            )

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
        self._model_ids(canvas, (x0 + x1) / 2, yc + width / 2, x1 - x0, step)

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
        self._model_ids(canvas, (cx + x1) / 2, yc + width / 2, x1 - cx, step)

    def _map(self, x, y, values):
        """A white map (countries solid, provinces dashed, thin frame) with the pipeline dots."""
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
        ax.imshow(self._fills, extent=(0, nc, nr, 0), interpolation="nearest", zorder=1)
        ax.set_xlim(0, nc)
        ax.set_ylim(nr, 0)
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
        cell_mm = MAP_MM / nc
        tiles = [t for t in values if t in self._anchors]
        # Biggest first, so that small dots stay visible where dots touch.
        tiles.sort(key=lambda t: -abs(values[t] - 0.5))
        vals = np.array([values[t] for t in tiles])
        dots = [
            Circle(self._anchors[t], radius=dot_diameter(v) / 2 / cell_mm)
            for t, v in zip(tiles, vals)
        ]
        ax.add_collection(
            PatchCollection(
                dots,
                facecolors=DOT_CMAP(np.clip(vals, 0, 1)),
                edgecolors=INK,
                linewidths=DOT_EDGE_LW,
                zorder=5,
                clip_on=False,  # a dot near the edge may cross the frame (user, 2026-12-08)
            )
        )

    def _scale(self, canvas):
        """Colour key under the pipeline: flat bottom, height at each value the dot diameter, coloured as the dots."""
        mid = (_x(0) + _x(COLS - 1) + MAP_MM) / 2
        x0, x1 = mid - SCALE_W_MM / 2, mid + SCALE_W_MM / 2
        yb = SCALE_BOTTOM  # flat bottom; the top rises to the dot diameter
        v = np.linspace(0, 1, 201)
        top = yb - dot_diameter(v)
        xs = x0 + v * (x1 - x0)
        outline = np.vstack([[[x0, yb]], np.c_[xs, top], [[x1, yb]], [[x0, yb]]])
        codes = [Path.MOVETO] + [Path.LINETO] * (len(outline) - 2) + [Path.CLOSEPOLY]
        clip = PathPatch(
            Path(outline, codes), facecolor="none", edgecolor="none", zorder=2
        )
        canvas.add_patch(clip)
        image = canvas.imshow(
            DOT_CMAP(v)[None, :, :3],
            extent=(x0, x1, yb, yb - DOT_MAX_MM),
            aspect="auto",
            interpolation="bilinear",
            zorder=2,
        )
        image.set_clip_path(clip)
        canvas.add_patch(
            PathPatch(
                Path(outline, codes),
                facecolor="none",
                edgecolor=INK,
                linewidth=FRAME_LW,  # as the colour key of the fifteen-map panel
                zorder=3,
            )
        )
        # Ticks as on the fifteen-map panel's colour key: labelled every 25, minor every 10.
        for ticks, length in ((SCALE_MINOR_TICKS, 0.45), (SCALE_TICKS, 0.8)):
            for t in ticks:
                x = x0 + (x1 - x0) * t / 100
                canvas.plot(
                    [x, x],
                    [yb, yb + length],
                    color=INK,
                    linewidth=FRAME_LW,
                    solid_capstyle="butt",
                    zorder=3,
                )
        for t in SCALE_TICKS:
            x = x0 + (x1 - x0) * t / 100
            canvas.text(
                x, yb + 1.0, str(t), fontsize=FONT, ha="center", va="top", color=INK
            )
        for x, text, ha in ((x0 - 1.5, "Worse", "right"), (x1 + 1.5, "Better", "left")):
            canvas.text(
                x,
                yb - DOT_MAX_MM / 2,
                text,
                fontsize=FONT,
                ha=ha,
                va="center",
                color=INK,
            )

    def _step_text(self, canvas):
        """Top-left: one line per step, the step in bold and what it keeps."""
        y = TOP_Y
        for step, text in STEP_TEXT.items():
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
            canvas.text(
                EDGE + 4.0, y, text, fontsize=FONT, ha="left", va="top", color=INK
            )
            y += LINE

    def _width_key(self, canvas):
        """Under the step legend, left-aligned: band stubs at 10^2, 10^4 and 10^6, with "compounds" beside them."""
        stub, gap = 5.0, 3.0  # mm
        wmax = band_width(max(WIDTH_KEY))
        yc = TOP_Y + 6 * LINE + 2.2 + wmax / 2  # a clear gap under the step legend
        ty = yc + wmax / 2 + 0.5
        x = EDGE
        for n in WIDTH_KEY:
            w = band_width(n)
            canvas.add_patch(
                Rectangle(
                    (x, yc - w / 2),
                    stub,
                    w,
                    facecolor=hue("silver", lighten=0.5),
                    edgecolor="none",
                )
            )
            canvas.text(
                x + stub / 2,
                ty,
                f"10$^{{{int(np.log10(n))}}}$",
                fontsize=FONT,
                ha="center",
                va="top",
                color=INK,
            )
            x += stub + gap
        canvas.text(
            x - gap + 1.0,
            yc,
            "compounds",
            fontsize=FONT,
            ha="left",
            va="center",
            color=INK,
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
