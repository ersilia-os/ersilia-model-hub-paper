"""Supplementary figure: endpoint analysis.

Nine panels:

    a      full width: a scheme from the models to the atlas. The Figure 1 b subtask waffle, drawn by
           the same class (``plots_metadata.TaskSubtaskWafflePlot``) at the same size (grid 43.3 mm
           wide, 2.4 mm squares) from step 01's ``subtask_counts.csv``; example endpoints over the
           reference library, their correlations and hit overlaps (illustrative values); and step
           22's atlas
    b      models by number of endpoints
    c-e    endpoints by declared type, share of unique values and share of empty values
    f, g   Spearman correlation of every endpoint pair, and Spearman against Pearson
    h, i   top-1k hit overlap of every endpoint pair, and Spearman against it

Panels b-i form a 2 x 4 grid under panel a. The figure is as wide as an A4 page (210 mm); its canvas
is half an A4 page high (148.5 mm) and is cropped under the last row when saved. Panel letters are
lowercase bold Arial at stylia's large font size. Like x03, this is a composite figure with panel
letters, a deliberate departure from the one-panel-per-file rule in ``docs/figure_conventions.md``.

Arial is read from ``Arial.ttf`` and ``Arial Bold.ttf`` in ~/.fonts or ~/.local/share/fonts (not in
the repo: Arial is not an open font).

Requires step 00 (reference library) and the outputs of steps 01 (subtask counts), 18
(``endpoints_all.csv``), 19 (``endpoint_pairs_all.csv.gz``), 20 (atlas layout) and 22 (atlas regions).

Panels f-i are drawn from the four summary CSVs below, which are reused if they exist: delete them
after step 19 changes, or the panels keep showing the old pairs.

Outputs
-------
    output/x04_endpoint_analysis/png/x04_endpoint_analysis.png   (600 dpi)
    output/x04_endpoint_analysis/pdf/x04_endpoint_analysis.pdf   (vector, fonts embedded)
    output/x04_endpoint_analysis/x04_correlation_histogram.csv   (panel f)
    output/x04_endpoint_analysis/x04_spearman_pearson_2d.csv     (panel g)
    output/x04_endpoint_analysis/x04_overlap_histogram.csv       (panel h)
    output/x04_endpoint_analysis/x04_spearman_overlap_2d.csv     (panel i)
"""

import functools
import json
import os
import sys

import matplotlib
import pandas as pd

matplotlib.use("Agg")
import matplotlib.patches as mpatches
import matplotlib.path as mpath
import matplotlib.pyplot as plt
import numpy as np
import stylia
from matplotlib import font_manager
from matplotlib.colors import LinearSegmentedColormap, LogNorm, to_rgba
from matplotlib.lines import Line2D
from matplotlib.transforms import Bbox

root = os.path.dirname(os.path.abspath(__file__))
sys.path.append(os.path.join(root, "..", "src"))

from stylia.colors import ArticleColors

from default import RANDOM_SEED, SUBTASK_DISPLAY, SUBTASK_PARENT
from plots_atlas import category_colors
from plots_atlas_terrain import pale
from plots_metadata import (
    _PLACED_AXES_PAD_MM,
    FIG1_FONTSIZE,
    FIG1_WAFFLE_COLS,
    FIG1_WAFFLE_WIDTH_MM,
    TaskSubtaskWafflePlot,
)
from plotting_base import CELL_MM
from plotting_colors import SUBTASK_COLORS

# Side column next to the waffle, top to bottom: a subtask is one square, None the ellipsis.
SIDE_COLUMN = ["Activity prediction", "Activity prediction", None,
               "Property prediction", "Property prediction", None,
               "Projection", "Projection"]
HIGHLIGHT_LW = 0.6  # outline of the linked squares, pt
LINK_LW = 0.4  # line from a waffle square to its column square, pt
LINK_CURVE = 0.4  # how far the Bezier handles reach, as a share of the link's horizontal run
LINK_DROP = 1.5  # handle length of a link that leaves a square downwards, in square pitches
SIDE_COLUMN_GAP = 1.0  # gap between the waffle and the column, in square pitches
SIDE_DOT_RADIUS = 0.09  # ellipsis dots between the groups, in square pitches
SIDE_DOT_STEP = 0.4
WAFFLE_PAD = TaskSubtaskWafflePlot._PAD
# Stack of rectangles right of the side column (placeholders for now), in square pitches.
# (model prefix, subtask, endpoints per model), one model per side-column square: placeholder names.
BAR_MODELS = [("A", "Activity prediction", [4, 1]), ("P", "Property prediction", [6, 1]),
              ("Pj", "Projection", [1, 2])]
# Each endpoint row is an embedding strip (as in x03's scheme): cells of one colour, random opacity.
EMB_CELLS = 30
EMB_GAP = 0.2  # white gap after each cell, as a share of the cell pitch
EMB_ALPHA = (0.2, 1.0)  # opacity range of the cells
HEAT_HIGH_SHARE = 0.15  # share of heatmap pairs with a high (illustrative) value
HEAT_LOW, HEAT_HIGH = (0.05, 0.25), (0.6, 0.85)  # ranges the low and high values are drawn from
HEAT_FLOOR_ALPHA = 0.15  # the heatmap colour at |Spearman| 0, as a share of CORR_COLOR over white
# Panels b and c: bars stacked by subtask, bottom to top.
BAR_SUBTASKS = ["Activity prediction", "Property prediction", "Projection"]
ENDPOINT_BINS = [0, 1, 10, np.inf]  # endpoints per model: 1, 2-10, more than 10 (user choice)
ENDPOINT_BIN_LABELS = ["1", "2-10", ">10"]
UNIQUE_BIN_LABELS = [">99", "90-99", "1-90", "<1"]  # share of unique values, %
EMPTY_BIN_LABELS = ["0", ">0"]  # share of empty values, % (user choice)
CORR_XLIM = (-0.5, 1.0)  # x range shown in f (user choice; few pairs fall below -0.5)
GRID_COLOR = "#d9d9d9"  # light grid of panels b-i
SP_BINS = 80  # panel g bins per axis over [-1, 1]
SO_BINS_X = 80  # panel i Spearman bins over [-1, 1]
SO_SPLIT = 0.1  # panel i: overlap below this fills the lower half of the y axis (user choice)
SO_AXIS_KNOTS = ([0, 0.1, 0.5, 1], [0, 0.5, 0.75, 1])  # panel i y axis: overlap -> position
SO_BINS_LOW, SO_BINS_HIGH = 50, 45  # panel i overlap bins below and above SO_SPLIT
OVERLAP_K = 1_000  # top-k of the hit overlap in panels h and i (user choice; also the chance line)
OVERLAP_COL = f"overlap_top_top_k{OVERLAP_K}"  # step 19 column of that overlap
OVERLAP_LABEL = f"Top-{OVERLAP_K // 1000}k hit overlap"
OVERLAP_HIST_BINS = 50  # hit overlap histogram bins over [0, 1]
CORR_HIST_BINS = 100  # Pearson / Spearman histogram bins over [-1, 1]
TYPE_LABELS = {"integer": "Integer", "float": "Float"}  # run_columns type -> axis label

# Abstract hexagon map between the plots and the atlas.
HEX_COLS = 6  # hexagons per row
HEX_ASPECT = 1.1  # hexagon map height over width
HEX_ARROW_PAD_MM = 0.6  # gap between an arrow's ends and what it joins
HEX_ARROW_HEAD = 5  # arrowhead size
HEX_PULL_LEN = 1.5  # small arrows above the marked icons: length, in hexagon radii
HEX_PULL_RISE = 0.95  # their height above the icon centre, in hexagon radii
HEX_PULL_HEAD = 4.5  # their arrowhead size
HEX_PULL_LW = 0.7  # their line width, pt
HEX_MARK_SCALE = 0.55  # symbols inside the hexagons, relative to the others
HEX_GREY = "#e3e3e3"  # hexagon fill
HEX_EDGE_LW = 0.9  # shared-edge line width at overlap 0.5, pt (scales with the value)
HEX_EDGE_HIGH_SHARE = 0.12  # share of neighbouring pairs with a strong (illustrative) overlap
HEX_EDGE_LOW, HEX_EDGE_HIGH = (0.15, 0.45), (0.65, 0.95)  # ranges of faint and strong overlaps
HEX_OUTLINE_LW = 0.35  # outline of the marked hexagons, pt
HEX_ARROW_TAG_DY_MM = 3.2  # arrow start, above the top of the dashed lines (clears * and **)
HEX_ARROW_RAD = -0.35  # bend of the Hit overlap -> map arrow
HEX_TEXT_PAD_MM = 1.0  # between the hexagon map and its text
# What the atlas layout does (step 20 places tiles by top-10,000 hit overlap, not by correlation).
HEX_TEXT = "Endpoints whose\ntop hits overlap\nend up close\ntogether"
HEX_GAP_MM = 3.5  # between the hexagon map and its neighbours (plots, atlas): room for arrows

# Atlas at the right of panel a.
# Four marked endpoints, two highly correlated pairs (A-B, C-D); illustrative, chosen for looks.
MARKS = [("A2-ep1", "*"), ("Pj2-ep1", "o"), ("A1-ep2", "+"), ("P1-ep3", "x")]
MARK_PAIRS = [(0, 1), (2, 3)]  # indices into MARKS; the first pair is outlined in the heatmap
HEAT_PAIR_VALUES = (0.97, 0.94)  # heatmap value of each marked pair (deepest purple)
MARK_SIZE = 3.6  # marker size, pt
MARK_EDGE_LW = 1.0  # line width of the plus and cross (and the circle/star edge), pt
# Country names shown on the atlas, and the text used for each.
ATLAS_LABELS = {"Antibacterial": "Antibacterial", "ADMET": "ADMET",
                "Antiparasitic": "Antiparasitic", "Chemical space": "Chemical\nspace"}
ATLAS_LABEL_SIZE = FIG1_FONTSIZE  # 6 pt, like the other text in panel a
ATLAS_LABEL_INSET = 0.6  # least gap between a label and the map's frame, grid cells
ATLAS_COUNTRY_LW = 0.5  # atlas country borders and frame, pt
ATLAS_PROVINCE_LW = 0.25  # atlas province borders, pt
ATLAS_PROVINCE_COLOR = "#9a9a9a"  # atlas province borders (grey)
ATLAS_MARK_R = 1.1  # radius of the two endpoint markers, grid cells
ATLAS_RIGHT = 0.98  # right edge of the atlas, figure fraction (panel a's right edge)
PAIR_TAGS = ["*", "**"]  # labels of the two outlined pairs (star-circle, plus-cross)
PAIR_X = {"correlation": (0.65, 0.3), "overlap": (0.5, 0.3)}  # each pair's place on each curve
PAIR_GUIDE_LW = 0.4  # diagonal guide lines from the marked rows to their pair's cell, pt
PAIR_TAG_PAD = 0.3  # between an outlined heatmap cell and its label, in square pitches
PLOTS = [("Correlation", "correlation"), ("Hit overlap", "overlap")]  # (x-axis title, curve)
PLOT_GAP = 1.0  # between the heatmap's right edge and the plots, in square pitches
PLOT_W_MM = 18.0  # size of each placeholder plot
PLOT_H_MM = 11.0
PLOT_YLABEL_MM = 0.0  # room left of a plot for axis text (none: no y ticks or title)
PLOT_LABEL_MM = 4.0  # room under a plot for its axis title
PLOT_LINK_PAD_MM = 1.0  # between a curve's end and its plot
CORR_GAP = 1.2  # between the strips' right edge and the correlation drawing, in square pitches
CORR_COLOR = ArticleColors().periwinkle  # stylia purple: the heatmap's strong end
BAR_TITLE_PAD = 0.3  # between the top embedding row and the library title
BAR_GROUP_GAP = 0.5  # extra vertical gap between two models' endpoints
BRACE_PAD = 0.7  # between a brace's arms and the endpoint names
BRACE_DEPTH = 0.8  # how far a brace's tip sticks out to the left
BARS_WIDTH = 12.0  # two thirds of the waffle's width
BARS_GAP = 4.5  # blank space between the side column and the longest endpoint name
BAR_LABEL_PAD = 0.4  # between an endpoint name and its rectangle
BARS_SPACING = 0.25  # vertical gap between rectangles

metadata_dir = os.path.join(root, "..", "output", "01_models_metadata")
atlas_layout_path = os.path.join(root, "..", "output", "20_endpoint_atlas_layout", "20_atlas_layout.csv")
geography_path = os.path.join(root, "..", "output", "22_atlas_terrain_maps", "22_geography.json")
pairs_all_path = os.path.join(root, "..", "output", "19_endpoint_pairs", "endpoint_pairs_all.csv.gz")
sp_hist_path = os.path.join(root, "..", "output", "x04_endpoint_analysis", "x04_spearman_pearson_2d.csv")
so_hist_path = os.path.join(root, "..", "output", "x04_endpoint_analysis", "x04_spearman_overlap_2d.csv")
overlap_hist_path = os.path.join(root, "..", "output", "x04_endpoint_analysis", "x04_overlap_histogram.csv")
corr_hist_path = os.path.join(root, "..", "output", "x04_endpoint_analysis", "x04_correlation_histogram.csv")
endpoints_path = os.path.join(root, "..", "data", "processed", "isaura_endpoint_cache",
                              "endpoints_all.csv")
reference_library_path = os.path.join(
    root, "..", "data", "raw", "compound_lists", "reference_library_smiles.csv"
)
output_dir = os.path.join(root, "..", "output", "x04_endpoint_analysis")
png_dir = os.path.join(output_dir, "png")
pdf_dir = os.path.join(output_dir, "pdf")
for d in (png_dir, pdf_dir):
    os.makedirs(d, exist_ok=True)
NAME = "x04_endpoint_analysis"

A4_W_MM, A4_H_MM = 210.0, 297.0
FIG_W_MM, FIG_H_MM = A4_W_MM, A4_H_MM / 2
MM = 1 / 25.4

INK = "#000000"  # pure black: outlines, links and ellipsis dots (stylia's off-black #2C3E50 reads blue)
BOTTOM_MARGIN_MM = 3.0  # white margin kept under the lowest element when cropping
SMALL_ROWS, SMALL_COLS = 2, 4  # the panels below a
SMALL_GAP_MM = 5.0  # between neighbouring small panel cells, across and down
SMALL_HEIGHT_SCALE = 0.6  # small panels at 60% of the height they could fill (user, 2026-12-09)
PANEL_INSET_MM = (9.0, 7.0)  # small panels' plot frame inset from the cell (left, bottom)
LETTER_DX_MM = 6.3  # panel letter, left of its panel's left edge
LABEL_GAP_MM = 6.0  # from the bottom of panel a's content to the top of panels b and c (room for the letters)
PLACEHOLDER = "#D9D9D9"  # light grey, placeholder only

FONT_DIRS = [os.path.expanduser("~/.fonts"), os.path.expanduser("~/.local/share/fonts")]


def register_arial() -> None:
    """Register Arial regular and bold with matplotlib and make it the default font.

    Raises
    ------
    FileNotFoundError
        If either Arial file is missing from FONT_DIRS.
    """
    for file_name in ("Arial.ttf", "Arial Bold.ttf"):
        paths = [os.path.join(d, file_name) for d in FONT_DIRS]
        found = [p for p in paths if os.path.isfile(p)]
        if not found:
            raise FileNotFoundError(f"{file_name} not found in {FONT_DIRS}")
        font_manager.fontManager.addfont(found[0])
    plt.rcParams["font.family"] = "Arial"
    plt.rcParams["pdf.fonttype"] = 42  # embed TrueType, so text stays editable in Illustrator


def placeholder(ax, label: str) -> None:
    """Turn an Axes into a grey placeholder box with a centred panel name."""
    ax.set_facecolor(PLACEHOLDER)
    ax.set_xticks([])
    ax.set_yticks([])
    for spine in ax.spines.values():
        spine.set_visible(False)
    ax.text(0.5, 0.5, f"panel {label}", transform=ax.transAxes, ha="center", va="center",
            fontsize=stylia.FONTSIZE, color="#7F7F7F")


def load_subtask_counts() -> pd.DataFrame:
    """Subtask counts in Figure 1 b order: by parent task (Task panel order), then by count.

    Mirrors the ordering in ``01_ersilia_metadata.py``, so the waffle fills in the same order.
    """
    tasks = pd.read_csv(os.path.join(metadata_dir, "task_counts.csv"))
    sub = pd.read_csv(os.path.join(metadata_dir, "subtask_counts.csv"))
    task_order = {t: i for i, t in enumerate(tasks["value"])}
    sub["parent"] = sub["value"].map(SUBTASK_PARENT)
    sub["task_rank"] = sub["parent"].map(task_order)
    sub = (sub.sort_values(["task_rank", "count"], ascending=[True, False])
           .drop(columns=["task_rank"]).reset_index(drop=True))
    sub["value"] = sub["value"].replace(SUBTASK_DISPLAY)
    return sub


def add_waffle(fig, box) -> TaskSubtaskWafflePlot:
    """Draw the Figure 1 b waffle at the top left of ``box`` (panel a), at its Figure 1 size.

    In Figure 1 the grid axes span the whole standalone figure, ``FIG1_WAFFLE_WIDTH_MM`` minus the
    saving pad, and are as tall as ``rows + 0.3`` square pitches; the same axes are placed here.
    The side column, endpoint rows and correlation heatmap are drawn in the same axes, outside its
    limits.
    """
    sub = load_subtask_counts()
    rows = -(-int(sub["count"].sum()) // FIG1_WAFFLE_COLS)
    cols_cells = (FIG1_WAFFLE_WIDTH_MM - _PLACED_AXES_PAD_MM) / CELL_MM
    grid_w_mm = cols_cells * CELL_MM
    grid_h_mm = grid_w_mm * (rows + 0.3) / (FIG1_WAFFLE_COLS + 0.3)
    w, h = grid_w_mm / FIG_W_MM, grid_h_mm / FIG_H_MM
    ax = fig.add_axes([box.x0, box.y1 - h, w, h])
    waffle = TaskSubtaskWafflePlot(ax=ax, sub=sub)
    align_legend_left(fig, ax)
    anchors = add_side_column(ax, sub, rows)
    x_end, ep_rows = add_endpoint_bars(ax, anchors)
    corr = artificial_matrix(len(ep_rows))
    x_heat, top_pair = add_correlation_heatmap(ax, x_end, ep_rows, corr)
    plots = add_distribution_plots(fig, ax, x_heat, ep_rows, top_pair)
    to_fig = ax.transData + fig.transFigure.inverted()
    rows_top = to_fig.transform((0, ep_rows[0][0]))[1]
    rows_bottom = to_fig.transform((0, ep_rows[-1][1]))[1]
    atlas = add_atlas(fig, rows_top, rows_bottom)
    add_hex_map(fig, ax, plots, atlas, rows_top, rows_bottom)
    return waffle


def align_legend_left(fig, ax) -> None:
    """Shift the waffle's legend left so its swatches start at the grid's left edge.

    Only x04 does this: the legend inside ``TaskSubtaskWafflePlot`` (shared with Figure 1) is left as
    it is, and moved here after it is drawn.
    """
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    leg = ax.get_legend()
    swatch_x0 = min(h.get_window_extent(renderer).x0 for h in leg.legend_handles)
    grid_x0 = ax.transData.transform((WAFFLE_PAD / 2, 0))[0]
    dx = (grid_x0 - swatch_x0) / ax.get_window_extent(renderer).width  # axes fraction
    x, y = leg.get_bbox_to_anchor().transformed(ax.transAxes.inverted()).p0
    leg.set_bbox_to_anchor((x + dx, y), transform=ax.transAxes)


def add_side_column(ax, sub: pd.DataFrame, rows: int) -> list[tuple[float, float]]:
    """A column just right of the waffle, linked to the waffle squares it stands for.

    ``SIDE_COLUMN`` slots, top to bottom, spaced evenly so the first square starts on the waffle's
    first row and the last ends on its last row. A slot is a subtask (one square in its colour; the
    subtasks the endpoint analysis covers, step 18) or ``None`` (a vertical ellipsis, for the models
    not drawn). Returns the right-edge midpoint of each column square, top to bottom.

    Each subtask's column squares are paired with its first waffle squares in fill order (reading
    order). Both squares of a pair are outlined and joined by a thin line, to show that the column
    takes its models from the waffle. Of the linked squares in one waffle row, the rightmost links
    from its right edge to the upper column square; the others link from their bottom edge to the
    lower ones, so no line runs across another linked square.
    """
    units = [v for v, c in zip(sub["value"], sub["count"]) for _ in range(int(c))]
    n_slots = {v: SIDE_COLUMN.count(v) for v in SIDE_COLUMN if v is not None}
    cells = {}  # subtask -> its first waffle (row, col) cells in fill order
    for i, v in enumerate(units):
        if len(cells.setdefault(v, [])) < n_slots.get(v, 0):
            cells[v].append(divmod(i, FIG1_WAFFLE_COLS))
    for rc in cells.values():
        rc.sort(key=lambda cell: (cell[0], -cell[1]))  # topmost row first, rightmost first in a row
    used = {v: 0 for v in cells}

    side = 1 - WAFFLE_PAD
    x = FIG1_WAFFLE_COLS + SIDE_COLUMN_GAP + WAFFLE_PAD / 2
    pitch = (rows - 1) / (len(SIDE_COLUMN) - 1)  # rows from one slot's top to the next
    outline = {"facecolor": "none", "edgecolor": INK, "linewidth": HIGHLIGHT_LW, "clip_on": False,
               "zorder": 3}
    anchors = []
    for k, subtask in enumerate(SIDE_COLUMN):
        top = 1 - k * pitch  # square tops sit at y = 1 - row
        if subtask is None:
            centre = top - 0.5
            for dy in (-SIDE_DOT_STEP, 0, SIDE_DOT_STEP):
                ax.add_patch(mpatches.Circle((x + side / 2, centre + dy), SIDE_DOT_RADIUS,
                                             facecolor=INK, edgecolor="none", clip_on=False))
            continue
        y = top - 1 + WAFFLE_PAD / 2
        ax.add_patch(mpatches.Rectangle((x, y), side, side, facecolor=SUBTASK_COLORS[subtask],
                                        edgecolor="none", clip_on=False))
        ax.add_patch(mpatches.Rectangle((x, y), side, side, **outline))
        anchors.append((x + side, y + side / 2))
        r, c = cells[subtask][used[subtask]]
        used[subtask] += 1
        wx, wy = c + WAFFLE_PAD / 2, -r + WAFFLE_PAD / 2
        ax.add_patch(mpatches.Rectangle((wx, wy), side, side, **outline))
        first_in_row = all(rr != r for rr, _ in cells[subtask][:used[subtask] - 1])
        start = (wx + side, wy + side / 2) if first_in_row else (wx + side / 2, wy)
        end = (x, y + side / 2)
        # A gentle S-curve (cubic Bezier): it leaves the waffle square straight out of the edge it
        # starts from (right, or down) and arrives horizontally at the column square.
        reach = LINK_CURVE * (end[0] - start[0])
        c1 = (start[0] + reach, start[1]) if first_in_row else (start[0], start[1] - LINK_DROP)
        c2 = (end[0] - reach, end[1])
        link = mpath.Path([start, c1, c2, end],
                          [mpath.Path.MOVETO, mpath.Path.CURVE4, mpath.Path.CURVE4, mpath.Path.CURVE4])
        ax.add_patch(mpatches.PathPatch(link, facecolor="none", edgecolor=INK, linewidth=LINK_LW,
                                        clip_on=False, zorder=2.5, capstyle="butt"))
    return anchors


def endpoint_groups() -> list[tuple[str, list[str]]]:
    """Placeholder endpoint names, grouped by model: ``{model}-ep{k}``, top to bottom.

    One group per square of the side column, in its order; models are numbered within their subtask
    (A, P, Pj) and take the number of endpoints given in ``BAR_MODELS``.
    """
    groups = []
    for prefix, subtask, n_endpoints in BAR_MODELS:
        for m, n in enumerate(n_endpoints, start=1):
            groups.append((subtask, [f"{prefix}{m}-ep{k}" for k in range(1, n + 1)]))
    return groups


def library_size() -> int:
    """Number of compounds in the reference library, counted from its file (minus the header)."""
    with open(reference_library_path) as fh:
        return sum(1 for _ in fh) - 1


def library_title() -> str:
    """Title over the embedding rows, with the reference library size counted from its file."""
    n = library_size()
    return f"Ersilia Reference Lib.\n({n / 1e6:.2f}M compounds)"


def draw_embedding(ax, x: float, y0: float, h: float, color: str, rng) -> None:
    """One endpoint row drawn as an embedding strip, as in the x03 scheme's CheMeleon/CLAMP rows.

    ``EMB_CELLS`` cells across ``BARS_WIDTH`` square pitches, each in ``color`` (the model's subtask
    colour) at a random opacity in ``EMB_ALPHA`` (illustrative values, seeded with ``RANDOM_SEED``).
    """
    lo, hi = EMB_ALPHA
    cell = BARS_WIDTH / EMB_CELLS
    for c, value in enumerate(rng.random(EMB_CELLS)):
        ax.add_patch(mpatches.Rectangle((x + c * cell, y0), cell * (1 - EMB_GAP), h,
                                        facecolor=color, alpha=lo + (hi - lo) * value,
                                        edgecolor="none", clip_on=False))


def curly_brace(x: float, y_top: float, y_bot: float, depth: float) -> mpath.Path:
    """A ``{`` from ``y_top`` to ``y_bot`` whose arms end at ``x`` and whose tip points left."""
    mid, xm, xt = (y_top + y_bot) / 2, x - depth / 2, x - depth
    q = (y_top - y_bot) / 4
    # Four cubic segments: top arm to the middle, out to the tip, back, and down to the bottom arm.
    verts = [(x, y_top), (xm, y_top), (xm, y_top - q * 0.4), (xm, mid + q),
             (xm, mid + q * 0.4), (xm, mid), (xt, mid),
             (xm, mid), (xm, mid - q * 0.4), (xm, mid - q),
             (xm, y_bot + q * 0.4), (xm, y_bot), (x, y_bot)]
    codes = [mpath.Path.MOVETO] + [mpath.Path.CURVE4] * 12
    return mpath.Path(verts, codes)


def add_endpoint_bars(ax, anchors: list[tuple[float, float]]) -> tuple[float, list[tuple]]:
    """Placeholder stack of grey rectangles right of the side column, each named on its left.

    One rectangle per endpoint in :func:`endpoint_groups`, equally spaced (with an extra
    ``BAR_GROUP_GAP`` between models) from the waffle's top edge down to the bottom of the waffle
    legend, ``BARS_WIDTH`` square pitches wide. The names are right-aligned ``BAR_LABEL_PAD`` left of
    the rectangles. A curly brace spans each model's names, and a curve joins its tip to that model's
    square in the side column (``anchors``).

    Returns the x of the strips' right edge and, per endpoint row top to bottom, ``(top, bottom,
    model index)``.
    """
    groups = endpoint_groups()
    rng = np.random.default_rng(RANDOM_SEED)
    if len(groups) != len(anchors):
        raise ValueError(f"{len(groups)} endpoint groups for {len(anchors)} side-column squares")
    fig = ax.figure
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    to_data = ax.transData.inverted()

    # Longest name, in square pitches, so the rectangles start just past it.
    probe = ax.text(0, 0, max((n for _, g in groups for n in g), key=len), fontsize=FIG1_FONTSIZE)
    ext = probe.get_window_extent(renderer)
    label_w = to_data.transform((ext.x1, 0))[0] - to_data.transform((ext.x0, 0))[0]
    probe.remove()

    x_names = FIG1_WAFFLE_COLS + SIDE_COLUMN_GAP + 1 + BARS_GAP  # left edge of the longest name
    x = x_names + label_w + BAR_LABEL_PAD
    legend_box = ax.get_legend().get_window_extent(renderer)
    top = 1 - WAFFLE_PAD / 2
    bottom = to_data.transform((0, legend_box.y0))[1]
    n_rows = sum(len(g) for _, g in groups)
    pitch = (top - bottom + BARS_SPACING - BAR_GROUP_GAP * (len(groups) - 1)) / n_rows
    h = pitch - BARS_SPACING

    y = top
    x_brace = x_names - BRACE_PAD
    ax.text(x + BARS_WIDTH / 2, top + BAR_TITLE_PAD, library_title(), fontsize=FIG1_FONTSIZE,
            ha="center", va="bottom", multialignment="center", clip_on=False)
    rows = []
    for g, ((subtask, group), (ax0, ay0)) in enumerate(zip(groups, anchors)):
        y_first = y
        for label in group:
            y0 = y - h
            rows.append((y, y0, g))
            draw_embedding(ax, x, y0, h, SUBTASK_COLORS[subtask], rng)
            ax.text(x - BAR_LABEL_PAD, y0 + h / 2, label, fontsize=FIG1_FONTSIZE, ha="right",
                    va="center", clip_on=False)
            y -= pitch
        y_last = y + BARS_SPACING  # bottom of the group's last rectangle
        y -= BAR_GROUP_GAP
        ax.add_patch(mpatches.PathPatch(curly_brace(x_brace, y_first, y_last, BRACE_DEPTH),
                                        facecolor="none", edgecolor=INK, linewidth=LINK_LW,
                                        clip_on=False, capstyle="butt"))
        tip = (x_brace - BRACE_DEPTH, (y_first + y_last) / 2)
        reach = LINK_CURVE * (tip[0] - ax0)
        link = mpath.Path([(ax0, ay0), (ax0 + reach, ay0), (tip[0] - reach, tip[1]), tip],
                          [mpath.Path.MOVETO, mpath.Path.CURVE4, mpath.Path.CURVE4, mpath.Path.CURVE4])
        ax.add_patch(mpatches.PathPatch(link, facecolor="none", edgecolor=INK, linewidth=LINK_LW,
                                        clip_on=False, capstyle="butt"))
    return x + BARS_WIDTH, rows


def draw_mark(ax, x: float, y: float, symbol: str, size: float = MARK_SIZE,
              edge_lw: float = MARK_EDGE_LW, **kw) -> None:
    """One of the four endpoint symbols (star, circle, plus, cross), solid black."""
    scale = {"*": 1.4, "o": 0.85}.get(symbol, 1.0)  # similar visual size for all four
    ax.plot([x], [y], marker=symbol, markersize=size * scale, markerfacecolor=INK,
            markeredgecolor=INK, markeredgewidth=edge_lw, linestyle="none", clip_on=False,
            zorder=5, **kw)


def row_labels() -> list[str]:
    """Endpoint row names, top to bottom (as on the figure)."""
    return [label for _, group in endpoint_groups() for label in group]


def marked_rows() -> list[int]:
    """Row index of each marked endpoint, in ``MARKS`` order."""
    labels = row_labels()
    return [labels.index(name) for name, _ in MARKS]


def artificial_matrix(n: int) -> np.ndarray:
    """Illustrative values for the heatmap: most pairs very low, a few very high (seeded).

    The endpoint rows are placeholders, so the heatmap shows made-up values chosen to read well:
    a share ``HEAT_HIGH_SHARE`` of pairs drawn from ``HEAT_HIGH`` and the rest from ``HEAT_LOW``,
    and the two marked pairs (``MARK_PAIRS``) set to ``HEAT_PAIR_VALUES``, the deepest of all.
    """
    rng = np.random.default_rng(RANDOM_SEED + 1)
    corr = np.eye(n)
    for i in range(n):
        for j in range(i + 1, n):
            lo, hi = HEAT_HIGH if rng.random() < HEAT_HIGH_SHARE else HEAT_LOW
            corr[i, j] = corr[j, i] = rng.uniform(lo, hi)
    rows = marked_rows()
    for (a, b), value in zip(MARK_PAIRS, HEAT_PAIR_VALUES):
        corr[rows[a], rows[b]] = corr[rows[b], rows[a]] = value
    return corr


def heatmap_cell(x0: float, rows: list[tuple], i: int, j: int) -> list[tuple[float, float]]:
    """Corners of the heatmap cell of rows ``i`` < ``j``: top, right, bottom, left.

    The corners are where the 45-degree lines from the top and bottom edges of row i cross those of
    row j, so a cell sits level with the midpoint of its two rows and the cells tile without
    overlap even with the gaps between models.
    """
    def corner(ya: float, yb: float) -> tuple[float, float]:
        return x0 + (ya - yb) / 2, (ya + yb) / 2

    (ti, bi, _), (tj, bj, _) = rows[i], rows[j]
    return [corner(ti, tj), corner(ti, bj), corner(bi, bj), corner(bi, tj)]


def add_correlation_heatmap(ax, x_end: float, rows: list[tuple], corr: np.ndarray) -> tuple:
    """Half matrix turned 45 degrees, attached right of the strips, marked pairs outlined.

    Shade runs from a pale tint of ``CORR_COLOR`` (0) to ``CORR_COLOR`` (1); the values are
    illustrative (:func:`artificial_matrix`). The four marked endpoints get their symbol between
    their strip and the heatmap, and both marked pairs' cells a black outline. Returns the x of
    the heatmap's left edge (its cells are :func:`heatmap_cell`) and that pair (i, j).
    """
    x0 = x_end + CORR_GAP
    # Zero is a very pale tint, not white, so every cell shows and the whole triangle reads.
    floor = to_rgba(CORR_COLOR, HEAT_FLOOR_ALPHA)
    floor = tuple(1 - floor[3] * (1 - c) for c in floor[:3])  # the tint over white, opaque
    cmap = LinearSegmentedColormap.from_list("corr", [floor, CORR_COLOR])
    for i in range(len(rows)):
        for j in range(i + 1, len(rows)):
            ax.add_patch(mpatches.Polygon(heatmap_cell(x0, rows, i, j), closed=True,
                                          facecolor=cmap(corr[i, j]), edgecolor="none",
                                          clip_on=False))
    marks = marked_rows()
    for k, (_, symbol) in enumerate(MARKS):  # symbols between the strips and the heatmap
        top, bottom, _ = rows[marks[k]]
        draw_mark(ax, x_end + CORR_GAP / 2, (top + bottom) / 2, symbol)
    pairs = [tuple(sorted((marks[p], marks[q]))) for p, q in MARK_PAIRS]
    def corner(ya: float, yb: float) -> tuple[float, float]:
        return x0 + (ya - yb) / 2, (ya + yb) / 2

    for (i, j), tag in zip(pairs, PAIR_TAGS):
        # Guide lines along the two 45-degree diagonals, from each row's middle at the heatmap's
        # left edge to the pair's cell (stopping at its edge), so the cell reads as "row i x row j".
        (ti, bi, _), (tj, bj, _) = rows[i], rows[j]
        mi, mj = (ti + bi) / 2, (tj + bj) / 2
        for a, b in ((corner(mi, mi), corner(mi, tj)), (corner(mj, mj), corner(bi, mj))):
            ax.plot([a[0], b[0]], [a[1], b[1]], color=INK, linewidth=PAIR_GUIDE_LW,
                    linestyle=(0, (2, 1.5)), dash_capstyle="butt", clip_on=False, zorder=2.5)
        cell = heatmap_cell(x0, rows, i, j)
        ax.add_patch(mpatches.Polygon(cell, closed=True, facecolor="none", edgecolor=INK,
                                      linewidth=HIGHLIGHT_LW, clip_on=False, zorder=3))
        ax.text(cell[1][0] + PAIR_TAG_PAD, cell[1][1], tag, ha="left", va="center",
                fontsize=FIG1_FONTSIZE, fontweight="bold", zorder=5)
    i, j = pairs[0]
    return x0, (int(i), int(j))


def placeholder_density(kind: str) -> tuple[np.ndarray, np.ndarray, tuple[float, float]]:
    """Illustrative density curve for a plot: x, y and the x range.

    ``"correlation"``: a Gaussian centred on 0 over [-1, 1]. ``"overlap"``: a right-skewed curve
    over [0, 1] (a Beta(1.5, 8) density), since most endpoint pairs share few of their top hits.
    """
    if kind == "correlation":
        x = np.linspace(-1, 1, 300)
        return x, np.exp(-(x / 0.3) ** 2 / 2), (-1, 1)
    x = np.linspace(0, 1, 300)
    return x, x ** 0.5 * (1 - x) ** 7, (0, 1)


def add_distribution_plots(fig, ax, x0: float, rows: list[tuple], top_pair: tuple) -> list:
    """Two placeholder plots right of the heatmap, joined to it by a brace-like pair of curves.

    The plots summarise the pairs in general, not any one pair: both curves start a little inside
    the heatmap's right-hand tip, behind its cells, and split up and down to the plots. Each plot
    (``PLOTS``: x-axis title, curve kind) is ``PLOT_W_MM`` x ``PLOT_H_MM``, with no ticks or grid,
    a bottom axis line and a vertical axis at 0 (centred for correlation, at the left for overlap). The top
    plot is level with the top of the endpoint rows; the bottom one ends, axis title included,
    level with their bottom.
    """
    to_fig = ax.transData + fig.transFigure.inverted()
    to_data = to_fig.inverted()
    tip = heatmap_cell(x0, rows, 0, len(rows) - 1)[1]  # right corner of the outermost cell
    top = to_fig.transform((0, rows[0][0]))[1]
    bottom = to_fig.transform((0, rows[-1][1]))[1]
    label_h = PLOT_LABEL_MM / FIG_H_MM  # room under each plot for its axis title
    h, w = PLOT_H_MM / FIG_H_MM, PLOT_W_MM / FIG_W_MM
    # The heatmap's right edges run at 45 degrees from its tip, so above and below the tip the
    # plots can tuck in towards it: each plot's left edge goes PLOT_GAP right of the heatmap edge at
    # the plot's height closest to the tip, and both take the larger of the two, to stay aligned.
    near = [top - h - label_h, bottom + label_h + h]  # bottom of the top plot, top of the bottom one
    edge = [tip[0] - abs(to_data.transform((0, y))[1] - tip[1]) for y in near]
    left = to_fig.transform((max(edge) + PLOT_GAP, 0))[0] + PLOT_YLABEL_MM / FIG_W_MM
    plots = []
    for k, (xlabel, kind) in enumerate(PLOTS):
        y0 = top - h if k == 0 else bottom + label_h
        pax = fig.add_axes([left, y0, w, h])
        x, y, xlim = placeholder_density(kind)
        pax.fill_between(x, y, color=CORR_COLOR, alpha=0.25, linewidth=0)
        pax.plot(x, y, color=CORR_COLOR, linewidth=0.8, clip_on=False)  # not cut at the edges
        pad = 0.02 * (xlim[1] - xlim[0])
        pax.set_xlim(xlim[0] - pad, xlim[1] + pad)
        pax.set_ylim(0, y.max() * 1.08)
        pax.set_xlabel(xlabel, fontsize=FIG1_FONTSIZE, labelpad=2, loc="left")  # clear of the link
        pax.set_xticks([])
        pax.set_yticks([])
        pax.grid(False)
        for side in ("top", "right", "left"):
            pax.spines[side].set_visible(False)
        # Each outlined heatmap pair as a dashed line, labelled with the same asterisks.
        for x_mark, tag in zip(PAIR_X[kind], PAIR_TAGS):
            pax.axvline(x_mark, color=INK, linewidth=HIGHLIGHT_LW, linestyle=(0, (2, 1.5)),
                        ymax=1 / 1.08, clip_on=False)
            pax.text(x_mark, pax.get_ylim()[1] / 1.08, tag, ha="center", va="bottom",
                     fontsize=FIG1_FONTSIZE, fontweight="bold")
        plots.append(pax)


    for pax in plots:
        pax.patch.set_visible(False)
    return plots


def draw_atlas(fig, rect: list[float]):
    """Draw step 22's atlas in ``rect`` (figure coordinates), coloured as in Figure 4.

    The regions are step 22's own (``22_geography.json``, grid units): country borders as solid
    black lines, province borders as thin grey ones, provinces filled with step 22's pale category
    colours, a few country names (``ATLAS_LABELS``) and no markers for now. Returns the map's Axes.
    """
    with open(geography_path) as fh:
        geo = json.load(fh)
    n = geo["shape"][0]
    aax = fig.add_axes(rect)
    # Territory colours as on step 22's base map (Figure 4): each province's category colour from
    # step 20's layout, faded towards white the same way (plots_atlas_terrain.pale).
    tint = category_colors(pd.read_csv(atlas_layout_path))
    n_r, n_c = geo["label_raster_shape"]
    lab = np.array([int(ch, 36) for ch in geo["label_raster"]]).reshape(n_r, n_c)
    # Provinces filled as vector shapes, so they stay editable in the PDF (user request 2026-12-17;
    # was an image): each is the 0.5 contour of its cells in the label raster, the rule step 22
    # uses for the border lines drawn on top. The raster is padded by one pixel (edge values) so
    # the fills reach the map's edge; hairline edges in the fill's own colour hide seams.
    padded = np.pad(lab, 1, mode="edge")
    px = (np.arange(n_c + 2) - 0.5) * n / n_c
    py = (np.arange(n_r + 2) - 0.5) * n / n_r
    for k, prov in enumerate(geo["provinces"]):
        fill = aax.contourf(px, py, (padded == k).astype(float), levels=[0.5, 1.5],
                            colors=[pale(tint[tuple(prov)])], zorder=0)
        fill.set_edgecolor("face")
        fill.set_linewidth(0.1)
    style = {"country": {"color": INK, "linewidth": ATLAS_COUNTRY_LW},
             "province": {"color": ATLAS_PROVINCE_COLOR, "linewidth": ATLAS_PROVINCE_LW}}
    for border in sorted(geo["borders"], key=lambda b: b["kind"] == "country"):  # countries on top
        for path in border["paths"]:
            xy = np.asarray(path)
            aax.plot(xy[:, 0], xy[:, 1], solid_capstyle="round", **style[border["kind"]])
    aax.set_xlim(0, n)
    aax.set_ylim(n, 0)
    # A few country names, horizontal, plain Arial, one size, each at the centre of its country's
    # pixels (step 22's own name anchors can sit near the map edge at this size).
    countries = [country for country, _ in geo["provinces"]]
    ys, xs = np.mgrid[0:n_r, 0:n_c]
    for country, text in ATLAS_LABELS.items():
        mask = np.isin(lab, [k for k, c in enumerate(countries) if c == country])
        cx, cy = (xs[mask].mean() + 0.5) * n / n_c, (ys[mask].mean() + 0.5) * n / n_r
        label = aax.text(cx, cy, text, ha="center", va="center",
                         fontsize=ATLAS_LABEL_SIZE, color=INK, zorder=4, linespacing=1.0)
        # Labels may cross into neighbouring regions, but not out of the map: shift inwards.
        half = label.get_window_extent(fig.canvas.get_renderer()).width / 2 / (
            aax.transData.transform((1, 0))[0] - aax.transData.transform((0, 0))[0])
        label.set_x(min(max(cx, half + ATLAS_LABEL_INSET), n - half - ATLAS_LABEL_INSET))
    aax.set_aspect("equal")
    aax.set_xticks([])
    aax.set_yticks([])
    aax.grid(False)
    for spine in aax.spines.values():
        spine.set_linewidth(ATLAS_COUNTRY_LW)
        spine.set_edgecolor(INK)
    return aax


def add_atlas(fig, rows_top: float, rows_bottom: float):
    """Step 22's atlas, a square as tall as the embedding rows, at panel a's right edge."""
    side_h = rows_top - rows_bottom
    w = side_h * FIG_H_MM / FIG_W_MM
    return draw_atlas(fig, [ATLAS_RIGHT - w, rows_bottom, w, side_h])


def add_hex_map(fig, ax, plots: list, atlas, rows_top: float, rows_bottom: float) -> None:
    """An abstract 2D map of endpoints as hexagons, between the two plots and the atlas.

    Each hexagon stands for an endpoint, all in grey; the edge shared by two neighbours is purple
    by their hit overlap (illustrative values, seeded): mostly faint, a few strong, and darkest for
    the two marked pairs, which sit on neighbouring hexagons carrying their symbols. The map is
    about as tall as wide (``HEX_ASPECT``) and centred on the rows, with ``HEX_TEXT`` under it.
    """
    left = max(p.get_position().x1 for p in plots) + HEX_GAP_MM / FIG_W_MM
    right = atlas.get_position().x0 - HEX_GAP_MM / FIG_W_MM
    w_mm = (right - left) * FIG_W_MM
    r = w_mm / ((HEX_COLS + 0.5) * np.sqrt(3))  # hexagon radius, mm (pointy-top)
    n_rows = int((HEX_ASPECT * w_mm - 2 * r) / (1.5 * r)) + 1
    h_mm = (n_rows - 1) * 1.5 * r + 2 * r
    y0 = (rows_top + rows_bottom) / 2 - h_mm / FIG_H_MM / 2  # centred on the rows
    hax = fig.add_axes([left, y0, right - left, h_mm / FIG_H_MM])
    hax.axis("off")
    hax.set_aspect("equal")

    r1 = (n_rows // 3) // 2 * 2  # even rows, so the two hexagons of a pair are side by side
    r2 = min((2 * n_rows // 3) // 2 * 2 + 1, n_rows - 1)
    cells = [(r1, 2), (r1, 3), (r2, 2), (r2, 3)]
    hex_marks = {cell: MARKS[k] for k, cell in enumerate(cells)}

    def pos(col: float, row: float) -> np.ndarray:
        return np.array([col + 0.5 * (int(row) % 2), row * np.sqrt(3) / 2])

    centres = {}
    for row in range(n_rows):
        for col in range(HEX_COLS):
            cx = (col + 0.5 * (row % 2) + 0.5) * np.sqrt(3) * r
            cy = (n_rows - 1 - row) * 1.5 * r + r
            centres[(row, col)] = (cx, cy)
            hax.add_patch(mpatches.RegularPolygon(
                (cx, cy), numVertices=6, radius=r, orientation=0, facecolor=HEX_GREY,
                edgecolor="none", zorder=1))
    # The shared edge of every two neighbouring hexagons, purple by their (illustrative) hit
    # overlap: mostly faint, a few strong, and the two marked pairs at the top of the scale.
    rng = np.random.default_rng(RANDOM_SEED + 2)
    cmap = LinearSegmentedColormap.from_list("edge", ["#ffffff", CORR_COLOR])
    marked_pairs = {frozenset((cells[0], cells[1])), frozenset((cells[2], cells[3]))}
    keys = sorted(centres)
    for k, a_cell in enumerate(keys):
        for b_cell in keys[k + 1:]:
            ca, cb = np.array(centres[a_cell]), np.array(centres[b_cell])
            gap = cb - ca
            if np.hypot(*gap) > 1.8 * r:
                continue
            perp = np.array([-gap[1], gap[0]]) / np.hypot(*gap) * r / 2
            mid = (ca + cb) / 2
            if frozenset((a_cell, b_cell)) in marked_pairs:
                value = 1.0
            elif rng.random() < HEX_EDGE_HIGH_SHARE:
                value = rng.uniform(*HEX_EDGE_HIGH)
            else:
                value = rng.uniform(*HEX_EDGE_LOW)
            hax.plot(*np.c_[mid - perp, mid + perp], color=cmap(value),
                     linewidth=HEX_EDGE_LW * (0.5 + value), solid_capstyle="round",
                     zorder=2 + value)  # darker (higher overlap) edges drawn on top
    hax.set_xlim(0, w_mm)
    hax.set_ylim(0, h_mm)
    for cell, (_, symbol) in hex_marks.items():
        draw_mark(hax, *centres[cell], symbol, size=MARK_SIZE * HEX_MARK_SCALE,
                  edge_lw=MARK_EDGE_LW * HEX_MARK_SCALE)
    # Small arrows right above each marked icon, pointing at its partner: the two endpoints drawn
    # towards each other.
    for a, b in ((cells[0], cells[1]), (cells[2], cells[3])):
        (xa, ya), (xb, yb) = centres[a], centres[b]
        half = HEX_PULL_LEN * r / 2
        for x, y, sign in ((xa, ya, 1), (xb, yb, -1)):
            y_arrow = y + HEX_PULL_RISE * r
            hax.add_patch(mpatches.FancyArrowPatch(
                (x - sign * half, y_arrow), (x + sign * half, y_arrow), arrowstyle="-|>",
                mutation_scale=HEX_PULL_HEAD, linewidth=HEX_PULL_LW, color=INK, shrinkA=0,
                shrinkB=0, zorder=6, clip_on=False))
    # Arrows: Hit overlap ("*" / "**") -> the hexagon map, and hexagon map -> atlas.
    pad_w = HEX_ARROW_PAD_MM / FIG_W_MM
    # From just above the midpoint between the "*" and "**" over the Hit overlap plot to just left
    # of the hexagon map, level with the "*" pair's row (outside the hexagons).
    pax = plots[1]
    x_tags = np.mean(PAIR_X["overlap"])
    tags = (pax.transData + fig.transFigure.inverted()).transform(
        (x_tags, pax.get_ylim()[1] / 1.08))
    tags = (tags[0], tags[1] + HEX_ARROW_TAG_DY_MM / FIG_H_MM)
    row_y = centres[cells[0]][1]
    hex_in = (hax.transData + fig.transFigure.inverted()).transform((0, row_y))
    hex_in = (hex_in[0] - pad_w, hex_in[1])
    arrows = [
        (tags, hex_in, f"arc3,rad={HEX_ARROW_RAD}"),
        # Map -> atlas: straight, at the same height as the incoming arrow's tip.
        ((right + pad_w, hex_in[1]), (atlas.get_position().x0 - pad_w, hex_in[1]), "arc3,rad=0"),
    ]
    for start, end, style in arrows:
        fig.add_artist(mpatches.FancyArrowPatch(
            start, end, transform=fig.transFigure, arrowstyle="-|>", connectionstyle=style,
            mutation_scale=HEX_ARROW_HEAD, linewidth=LINK_LW, color=INK, shrinkA=0, shrinkB=0))
    fig.text((left + right) / 2, y0 - HEX_TEXT_PAD_MM / FIG_H_MM, HEX_TEXT, ha="center",
             va="top", fontsize=FIG1_FONTSIZE, linespacing=1.1)



def load_overlap_histogram() -> pd.DataFrame:
    """Histogram of the top-1k hit overlap over every endpoint pair, cached.

    The overlap is step 19's share of one endpoint's top-1,000 compounds also in the other's top
    1,000 (0 to 1). ``OVERLAP_HIST_BINS`` bins over [0, 1], for all pairs and split into pairs
    within one model (``_same``) and across models (``_diff``); written to
    ``x04_overlap_histogram.csv`` and rebuilt if a column is missing. Pairs with no overlap value
    (a constant endpoint) are not counted.
    """
    col = OVERLAP_COL
    if os.path.exists(overlap_hist_path):
        hist = pd.read_csv(overlap_hist_path)
        if col + "_same" in hist:
            return hist
    pairs = pairs_table()
    edges = np.linspace(0, 1, OVERLAP_HIST_BINS + 1)
    hist = pd.DataFrame({"bin_left": edges[:-1], "bin_right": edges[1:]})
    for suffix, counts in split_hist(pairs[col].clip(0, 1), pairs["same_model"], edges).items():
        hist[col + suffix] = counts
    hist.to_csv(overlap_hist_path, index=False)
    return hist


def draw_overlap_histogram(ax, hist: pd.DataFrame, col: str, xlabel: str) -> None:
    """Panel h: hit overlap over all endpoint pairs, same vs different models, log shares.

    A dashed line marks the overlap expected by chance, ``OVERLAP_K`` over the library size.
    """
    draw_split_hist(ax, hist, col)
    ax.set_yscale("log")
    shares = [hist[col + sfx] / hist[col + sfx].sum() for sfx in ("_same", "_diff")]
    low = min(sh[sh > 0].min() for sh in shares)
    top = max(sh.max() for sh in shares)
    # Expected overlap of two unrelated endpoints: k / N (top 1,000 of the library).
    chance = OVERLAP_K / library_size()
    ax.axvline(chance, color=INK, linewidth=HIGHLIGHT_LW, linestyle=(0, (2, 1.5)))
    ax.text(chance + 0.02, top * 2.2, f"Chance: {chance:.4f}", ha="left", va="center",
            fontsize=FIG1_FONTSIZE)
    ax.set_xlim(0, 1)
    ax.set_ylim(low * 0.5, top * 8)
    split_legend(ax, ("Different", "Same"))
    ax.set_xlabel(xlabel, fontsize=FIG1_FONTSIZE)
    ax.set_ylabel("Share of pairs", fontsize=FIG1_FONTSIZE)
    ax.tick_params(labelsize=FIG1_FONTSIZE)
    light_grid(ax)


def overlap_edges() -> np.ndarray:
    """Panel i's overlap bin edges: fine below ``SO_SPLIT`` (where most pairs are), coarser above."""
    return np.r_[np.linspace(0, SO_SPLIT, SO_BINS_LOW + 1),
                 np.linspace(SO_SPLIT, 1, SO_BINS_HIGH + 1)[1:]]


def load_spearman_overlap_2d() -> pd.DataFrame:
    """2D histogram of Spearman against top-1k hit overlap over every endpoint pair, cached.

    ``SO_BINS_X`` bins over Spearman [-1, 1] and :func:`overlap_edges` over overlap [0, 1], from
    step 19's 1.1 GB pairs file, written once (non-empty bins only) to
    ``x04_spearman_overlap_2d.csv`` (with a bin signature; rebuilt if the bins change). Pairs
    missing either value (a constant endpoint) are not counted. The Spearman correlation between
    the two measures over all pairs is printed when the cache is built.
    """
    sx, oy = np.linspace(-1, 1, SO_BINS_X + 1), overlap_edges()
    signature = f"{SO_BINS_X}x{SO_BINS_LOW}+{SO_BINS_HIGH}@{SO_SPLIT}/k{OVERLAP_K}"
    if os.path.exists(so_hist_path):
        cached = pd.read_csv(so_hist_path)
        if "rho" in cached and cached["bins"].iloc[0] == signature:
            return cached
    pairs = pairs_table()[["spearman", OVERLAP_COL]].dropna()
    rho = pairs["spearman"].corr(pairs[OVERLAP_COL], method="spearman")
    print(f"[x04] Spearman vs top-1k overlap over {len(pairs):,} pairs: rho = {rho:.3f}")
    counts, _, _ = np.histogram2d(pairs["spearman"].clip(-1, 1),
                                  pairs[OVERLAP_COL].clip(0, 1), bins=[sx, oy])
    i, j = np.nonzero(counts)
    out = pd.DataFrame({"spearman_left": sx[i], "spearman_right": sx[i + 1],
                        "overlap_left": oy[j], "overlap_right": oy[j + 1],
                        "pairs": counts[i, j].astype(int), "bins": signature, "rho": rho})
    out.to_csv(so_hist_path, index=False)
    return out


def split_axis(y):
    """Panel i's y scale: piecewise linear through ``SO_AXIS_KNOTS`` (data -> axis fraction).

    Overlap 0-0.1 fills the lower half; 0.1-0.5 and 0.5-1 a quarter each, so 0.5 sits midway
    between 0.1 and 1.
    """
    data, axis = SO_AXIS_KNOTS
    return np.interp(np.asarray(y, dtype=float), data, axis)


def split_axis_inverse(v):
    """Inverse of :func:`split_axis`."""
    data, axis = SO_AXIS_KNOTS
    return np.interp(np.asarray(v, dtype=float), axis, data)


def draw_spearman_vs_overlap(ax, hist2d: pd.DataFrame) -> None:
    """Panel i: Spearman against top-1k hit overlap, pair density on a log colour scale.

    The y axis is split (:func:`split_axis`): overlap up to ``SO_SPLIT`` takes the lower half, so
    the low-overlap mass where nearly all pairs sit is readable; a dashed line marks the split.
    """
    sx, oy = np.linspace(-1, 1, SO_BINS_X + 1), overlap_edges()
    grid = np.full((len(oy) - 1, SO_BINS_X), np.nan)
    ix = np.round((hist2d["spearman_left"] + 1) / 2 * SO_BINS_X).astype(int)
    iy = np.searchsorted(np.round(oy, 9), np.round(hist2d["overlap_left"], 9))
    grid[iy, ix] = hist2d["pairs"]
    cmap = LinearSegmentedColormap.from_list("so", [pale(CORR_COLOR, 0.85), CORR_COLOR, INK])
    ax.set_yscale("function", functions=(split_axis, split_axis_inverse))
    # Vector cells, so they stay editable in the PDF; hairline edges in each cell's own colour keep
    # seams from showing between them (user request 2026-12-17; was rasterised at 100 dpi).
    ax.pcolormesh(sx, oy, grid, cmap=cmap, norm=LogNorm(vmin=1, vmax=np.nanmax(grid)),
                  edgecolors="face", linewidth=0.1)
    ax.axhline(SO_SPLIT, color="#9a9a9a", linewidth=0.4, linestyle=(0, (2, 1.5)))
    ax.set_xlim(-1, 1)
    ax.set_ylim(0, 1)
    ax.set_yticks([0, 0.05, SO_SPLIT, 0.5, 1])
    ax.set_yticklabels(["0", "0.05", "0.1", "0.5", "1"])
    ax.set_xlabel("Spearman correlation", fontsize=FIG1_FONTSIZE)
    ax.set_ylabel(OVERLAP_LABEL, fontsize=FIG1_FONTSIZE)
    ax.tick_params(labelsize=FIG1_FONTSIZE)
    light_grid(ax)
    ax.text(0.04, 0.95, f"ρ = {hist2d['rho'].iloc[0]:.2f}", transform=ax.transAxes, ha="left",
            va="top", fontsize=FIG1_FONTSIZE)


def load_spearman_pearson_2d() -> pd.DataFrame:
    """2D histogram of Pearson against Spearman over every endpoint pair, cached.

    ``SP_BINS`` bins over [-1, 1] on each axis, from step 19's 1.1 GB pairs file, written once
    (non-empty bins only, with a bin signature) to ``x04_spearman_pearson_2d.csv``. Pairs missing
    either value are not counted. The Spearman correlation between the two over all pairs is
    printed when the cache is built.
    """
    signature = f"{SP_BINS}"
    if os.path.exists(sp_hist_path):
        cached = pd.read_csv(sp_hist_path)
        if "rho" in cached and str(cached["bins"].iloc[0]) == signature:
            return cached
    pairs = pairs_table()[["pearson", "spearman"]].dropna()
    rho = pairs["pearson"].corr(pairs["spearman"], method="spearman")
    print(f"[x04] Pearson vs Spearman over {len(pairs):,} pairs: rho = {rho:.3f}")
    edges = np.linspace(-1, 1, SP_BINS + 1)
    counts, _, _ = np.histogram2d(pairs["spearman"].clip(-1, 1), pairs["pearson"].clip(-1, 1),
                                  bins=[edges, edges])
    i, j = np.nonzero(counts)
    out = pd.DataFrame({"spearman_left": edges[i], "pearson_left": edges[j],
                        "pairs": counts[i, j].astype(int), "bins": signature, "rho": rho})
    out.to_csv(sp_hist_path, index=False)
    return out


def draw_spearman_vs_pearson(ax, hist2d: pd.DataFrame) -> None:
    """Panel g: Spearman (x) against Pearson (y), pair density on a log colour scale."""
    edges = np.linspace(-1, 1, SP_BINS + 1)
    grid = np.full((SP_BINS, SP_BINS), np.nan)
    ix = np.round((hist2d["spearman_left"] + 1) / 2 * SP_BINS).astype(int)
    iy = np.round((hist2d["pearson_left"] + 1) / 2 * SP_BINS).astype(int)
    grid[iy, ix] = hist2d["pairs"]
    cmap = LinearSegmentedColormap.from_list("sp", [pale(CORR_COLOR, 0.85), CORR_COLOR, INK])
    # Vector cells with hairline edges, as in panel i.
    ax.pcolormesh(edges, edges, grid, cmap=cmap, norm=LogNorm(vmin=1, vmax=np.nanmax(grid)),
                  edgecolors="face", linewidth=0.1)
    ax.set_xlim(-1, 1)
    ax.set_ylim(-1, 1)
    ax.set_xlabel("Spearman correlation", fontsize=FIG1_FONTSIZE)
    ax.set_ylabel("Pearson correlation", fontsize=FIG1_FONTSIZE)
    ax.tick_params(labelsize=FIG1_FONTSIZE)
    light_grid(ax)
    ax.text(0.04, 0.95, f"ρ = {hist2d['rho'].iloc[0]:.2f}", transform=ax.transAxes, ha="left",
            va="top", fontsize=FIG1_FONTSIZE)


def light_grid(ax, on_top: bool = False) -> None:
    """Thin light-grey grid on both axes, as in panels b-e; ``on_top`` for filled 2D plots."""
    ax.grid(True, axis="both", linewidth=0.3, color=GRID_COLOR, alpha=0.8 if on_top else 1)
    ax.set_axisbelow(not on_top)


def load_used_endpoints() -> pd.DataFrame:
    """Step 18's endpoints that enter the analysis (``use``), with the figure's subtask labels."""
    t = pd.read_csv(endpoints_path, usecols=["model_id", "subtask", "endpoint", "type", "use",
                                             "n_missing", "n_distinct"])
    t = t[t["use"]].copy()
    t["subtask"] = t["subtask"].replace(SUBTASK_DISPLAY)
    return t


def stacked_bars(ax, table: pd.DataFrame, xlabel: str, ylabel: str) -> None:
    """Bars stacked by subtask (columns of ``table``, bottom to top), one bar per row."""
    x = np.arange(len(table))
    base = np.zeros(len(table))
    for subtask in table.columns:
        ax.bar(x, table[subtask], bottom=base, width=0.7, color=SUBTASK_COLORS[subtask],
               edgecolor="none")
        base += table[subtask].to_numpy()
    ax.set_xticks(x, table.index)
    ax.set_xlim(-0.6, len(table) - 0.4)
    ax.set_ylim(0, base.max() * 1.08)
    ax.set_xlabel(xlabel, fontsize=FIG1_FONTSIZE)
    ax.set_ylabel(ylabel, fontsize=FIG1_FONTSIZE)
    ax.tick_params(labelsize=FIG1_FONTSIZE)
    ax.grid(False)
    ax.grid(axis="y", linewidth=0.3, color=GRID_COLOR)
    ax.set_axisbelow(True)


def draw_models_by_endpoint_count(ax, endpoints: pd.DataFrame) -> None:
    """Panel b: models with 1, 2-10 and more than 10 endpoints, stacked by subtask."""
    per_model = endpoints.groupby("model_id").agg(n=("endpoint", "size"),
                                                   subtask=("subtask", "first"))
    per_model["bin"] = pd.cut(per_model["n"], ENDPOINT_BINS, labels=ENDPOINT_BIN_LABELS)
    table = (pd.crosstab(per_model["bin"], per_model["subtask"])
             .reindex(index=ENDPOINT_BIN_LABELS, columns=BAR_SUBTASKS, fill_value=0))
    stacked_bars(ax, table, "Endpoints per model", "Models")


def draw_endpoints_by_type(ax, endpoints: pd.DataFrame) -> None:
    """Panel c: endpoints by declared type (run_columns), stacked by subtask."""
    table = (pd.crosstab(endpoints["type"], endpoints["subtask"])
             .reindex(index=list(TYPE_LABELS), columns=BAR_SUBTASKS, fill_value=0)
             .rename(index=TYPE_LABELS))
    stacked_bars(ax, table, "Endpoint type", "Endpoints")


def binned_by_subtask(endpoints: pd.DataFrame, labels: list[str]) -> pd.DataFrame:
    """Endpoint counts per bin (``endpoints["bin"]``) and subtask, bins in ``labels`` order."""
    return (pd.crosstab(endpoints["bin"], endpoints["subtask"])
            .reindex(index=labels, columns=BAR_SUBTASKS, fill_value=0))


def draw_endpoints_by_unique_share(ax, endpoints: pd.DataFrame) -> None:
    """Panel d: endpoints by their share of unique values among the compounds they score."""
    n = library_size()
    share = 100 * endpoints["n_distinct"] / (n - endpoints["n_missing"])
    e = endpoints.assign(bin=np.select(
        [share > 99, share > 90, share >= 1], UNIQUE_BIN_LABELS[:3],
        default=UNIQUE_BIN_LABELS[3]))
    stacked_bars(ax, binned_by_subtask(e, UNIQUE_BIN_LABELS), "Unique values (%)", "Endpoints")


def draw_endpoints_by_empty_share(ax, endpoints: pd.DataFrame) -> None:
    """Panel e: endpoints by their share of empty (missing) values over the library."""
    share = 100 * endpoints["n_missing"] / library_size()
    e = endpoints.assign(bin=np.where(share == 0, EMPTY_BIN_LABELS[0], EMPTY_BIN_LABELS[1]))
    stacked_bars(ax, binned_by_subtask(e, EMPTY_BIN_LABELS), "Empty values (%)", "Endpoints")


@functools.lru_cache(maxsize=1)
def pairs_table() -> pd.DataFrame:
    """The step 19 columns the f-i summaries need, read once per run (only if a cache is rebuilt).

    Pairs missing a value (a constant endpoint) keep NaN there and are dropped per summary.
    """
    cols = ["pearson", "spearman", OVERLAP_COL, "same_model"]
    return pd.read_csv(pairs_all_path, usecols=cols)


def split_hist(values: pd.Series, same: pd.Series, edges: np.ndarray) -> dict:
    """Counts per bin for all pairs, pairs within one model and pairs across models."""
    keep = values.notna()
    v, sm = values[keep], same[keep].astype(bool)
    return {"": np.histogram(v, bins=edges)[0], "_same": np.histogram(v[sm], bins=edges)[0],
            "_diff": np.histogram(v[~sm], bins=edges)[0]}


def load_correlation_histogram() -> pd.DataFrame:
    """Histogram of Spearman (and Pearson) over every endpoint pair in step 19, cached.

    ``CORR_HIST_BINS`` bins over [-1, 1], for all pairs and split into pairs within one model
    (``_same``) and across models (``_diff``); written to ``x04_correlation_histogram.csv`` and
    rebuilt if a column is missing. Pairs with no correlation (a constant endpoint) are not counted.
    """
    if os.path.exists(corr_hist_path):
        hist = pd.read_csv(corr_hist_path)
        if "spearman_same" in hist:
            return hist
    pairs = pairs_table()
    edges = np.linspace(-1, 1, CORR_HIST_BINS + 1)
    hist = pd.DataFrame({"bin_left": edges[:-1], "bin_right": edges[1:]})
    for col in ("pearson", "spearman"):
        for suffix, counts in split_hist(pairs[col].clip(-1, 1), pairs["same_model"], edges).items():
            hist[col + suffix] = counts
    hist.to_csv(corr_hist_path, index=False)
    return hist


def draw_split_hist(ax, hist: pd.DataFrame, col: str) -> None:
    """Same-model and different-model distributions of ``col``, each as a share of its pairs."""
    left, right = hist["bin_left"].to_numpy(), hist["bin_right"].to_numpy()
    x = np.r_[left, right[-1]]
    for suffix, label, face, line in (("_diff", "Different models", pale(CORR_COLOR, 0.55), None),
                                      ("_same", "Same model", CORR_COLOR, CORR_COLOR)):
        share = hist[col + suffix].to_numpy() / hist[col + suffix].sum()
        y = np.r_[share, share[-1]]
        ax.fill_between(x, y, step="post", color=face, alpha=0.35 if line else 0.8, linewidth=0,
                        label=label)
        if line:
            ax.step(x, y, where="post", color=line, linewidth=0.6)


def approx_count(n: int) -> str:
    """A pair count rounded for a legend: 392,781 -> "~0.4M", 1,900,132 -> "~1.9M"."""
    return f"~{n / 1e6:.1f}M" if n >= 1e5 else f"~{round(n, -3):,.0f}"


def split_legend(ax, labels: tuple[str, str] = ("Different models", "Same model")) -> None:
    """Legend of the different-model (pale fill) and same-model (purple line) curves."""
    handles = [mpatches.Patch(facecolor=pale(CORR_COLOR, 0.55), alpha=0.8, linewidth=0,
                              label=labels[0]),
               Line2D([0], [0], color=CORR_COLOR, linewidth=0.8, label=labels[1])]
    ax.legend(handles=handles, fontsize=FIG1_FONTSIZE, frameon=False, loc="upper right",
              handlelength=1.2, borderaxespad=0.2)


def draw_correlation_histogram(ax, hist: pd.DataFrame, col: str, xlabel: str) -> None:
    """Panel f: one correlation over all endpoint pairs, same model vs different models."""
    draw_split_hist(ax, hist, col)
    split_legend(ax, (f"Different models ({approx_count(int(hist[col + '_diff'].sum()))})",
                      f"Same model ({approx_count(int(hist[col + '_same'].sum()))})"))
    ax.set_xlim(*CORR_XLIM)
    ax.set_ylim(0, None)
    ax.set_xlabel(xlabel, fontsize=FIG1_FONTSIZE)
    ax.set_ylabel("Share of pairs", fontsize=FIG1_FONTSIZE)
    ax.tick_params(labelsize=FIG1_FONTSIZE)
    light_grid(ax)


def main() -> None:
    stylia.set_format("print")
    stylia.set_style("article")
    register_arial()

    size_in = stylia.get_size()  # stylia print width, inches
    fig, _ = stylia.create_figure(nrows=2, ncols=2, width=FIG_W_MM * MM / size_in,
                                  height=FIG_H_MM * MM / size_in)
    # Panel a spans both columns of the top row: replace the two top Axes with one.
    gs = fig.axes[0].get_subplotspec().get_gridspec()
    for ax in fig.axes[:2]:
        ax.remove()
    ax_a = fig.add_subplot(gs[0, :])
    ax_b, ax_c = fig.axes[0], fig.axes[1]
    fig.set_layout_engine("none")  # fixed margins below; stylia turns on tight_layout
    gs.update(left=0.05, right=0.98, top=0.95, bottom=0.04, hspace=0.18, wspace=0.12)

    ax_a.set_axis_off()  # panel a is drawn on its own Axes, on top of this one
    waffle = add_waffle(fig, ax_a.get_position())

    # Panel a ends where its content ends (the waffle legend); b and c take the rest of the height.
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    panel_a_axes = [a for a in fig.axes if a not in (ax_a, ax_b, ax_c)]  # waffle + plots
    content_y0 = min(a.get_tightbbox(renderer).transformed(fig.transFigure.inverted()).y0
                     for a in panel_a_axes)
    top_a = ax_a.get_position().y1
    ax_a.set_position([ax_a.get_position().x0, content_y0, ax_a.get_position().width,
                       top_a - content_y0])
    top_bc = content_y0 - LABEL_GAP_MM / FIG_H_MM

    # Below panel a: a grid of SMALL_ROWS x SMALL_COLS equal panels with equal gaps (SMALL_GAP_MM,
    # the same across and down, room for each panel's letter), filling the remaining height.
    box_bc = ax_b.get_position()
    right = ax_c.get_position().x1
    bottom = box_bc.y0
    ax_b.remove()
    ax_c.remove()
    gap_w, gap_h = SMALL_GAP_MM / FIG_W_MM, SMALL_GAP_MM / FIG_H_MM
    h = SMALL_HEIGHT_SCALE * (top_bc - bottom - (SMALL_ROWS - 1) * gap_h) / SMALL_ROWS
    # Each panel's plot frame is inset by PANEL_INSET_MM (left, bottom) inside its cell, so tick
    # labels and axis titles stay in the cell. The first column's frames (b, f) start exactly at
    # the waffle's left edge; the last column's end at panel a's right edge.
    in_l, in_b = PANEL_INSET_MM[0] / FIG_W_MM, PANEL_INSET_MM[1] / FIG_H_MM
    to_fig = waffle.ax.transData + fig.transFigure.inverted()
    frame_left = to_fig.transform((WAFFLE_PAD / 2, 0))[0]
    frame_w = (right - frame_left - (SMALL_COLS - 1) * (gap_w + in_l)) / SMALL_COLS
    small, frames = [], []
    for r in range(SMALL_ROWS):
        for c in range(SMALL_COLS):
            x0, y0 = frame_left + c * (frame_w + gap_w + in_l), top_bc - (r + 1) * h - r * gap_h
            frames.append((x0, y0 + h))
            small.append(fig.add_axes([x0, y0 + in_b, frame_w, h - in_b]))

    endpoints = load_used_endpoints()
    draw_models_by_endpoint_count(small[0], endpoints)
    draw_endpoints_by_type(small[1], endpoints)
    draw_endpoints_by_unique_share(small[2], endpoints)
    draw_endpoints_by_empty_share(small[3], endpoints)
    hist = load_correlation_histogram()
    draw_correlation_histogram(small[4], hist, "spearman", "Spearman correlation")
    draw_spearman_vs_pearson(small[5], load_spearman_pearson_2d())
    overlap = load_overlap_histogram()
    draw_overlap_histogram(small[6], overlap, OVERLAP_COL, OVERLAP_LABEL)
    draw_spearman_vs_overlap(small[7], load_spearman_overlap_2d())
    # Every letter sits as far left of its panel's frame as "a" sits left of the waffle.
    letters = "abcdefghijklmnopqrstuvwxyz"
    box = ax_a.get_position()
    a_x = box.x0 - LETTER_DX_MM / FIG_W_MM
    corners = [(frame_left, box.y1), *frames]  # frame left and top of each panel
    for k, ax in enumerate([ax_a, *small]):
        if k > 8:  # every small panel is drawn
            placeholder(ax, letters[k])
        x, y = corners[k]
        fig.text(x - (frame_left - a_x), y + 0.01, letters[k],
                 fontsize=stylia.FONTSIZE_BIG, fontweight="bold", ha="left", va="bottom")

    # Crop the empty strip under the last row of panels: keep the full A4 width and the top, and
    # end BOTTOM_MARGIN_MM under the lowest drawn element, so no panel moves or changes size.
    fig.canvas.draw()
    content_bottom = fig.get_tightbbox(fig.canvas.get_renderer()).y0  # inches
    width_in, height_in = fig.get_size_inches()
    crop_y0 = max(content_bottom - BOTTOM_MARGIN_MM * MM, 0)
    crop = Bbox([[0, crop_y0], [width_in, height_in]])
    fig.savefig(os.path.join(png_dir, f"{NAME}.png"), dpi=600, bbox_inches=crop)
    fig.savefig(os.path.join(pdf_dir, f"{NAME}.pdf"), bbox_inches=crop,
                metadata={"CreationDate": None})
    plt.close(fig)
    print(f"[x04] wrote {NAME} ({FIG_W_MM:.0f} x {(height_in - crop_y0) / MM:.1f} mm); waffle has "
          f"{waffle.blank} unfilled trailing cells")


if __name__ == "__main__":
    main()
