"""MolPort selection pipeline: blank atlas maps joined by bands, one band per filtering step.

The panel is 2 x 6 cells (180 x 60 mm, the full page width under the legend and the fifteen-map panel). Each
dataset of the step 25 selection tree is a blank 21.6 mm atlas map (the size of the maps in the fifteen-map
panel): country borders solid, province borders dashed. Bands join the maps, one per step, F1 to F6. A band's
width follows the number of compounds the step keeps, on a log scale; its colour is the atlas country of the
step's models. The top-left corner lists the models of each step.

On each map, one dot per atlas tile that holds a column the pipeline filters on (step 25), placed at the tile's
anchor (``tile_anchors`` in src/plots_atlas_circles.py). A dot's value is the dataset's log2 enrichment against MolPort: the share in
MolPort's top 10% for a continuous column, the flagged share for a binary filter, averaged over the tile's
pipeline columns and capped at 8x. No direction is applied (user decision 2026-12-15): green means higher than
MolPort, red lower, whatever the step wants. At 1x the dot is small and white; it grows towards 8x either way.
"""

import math
import os

import numpy as np
import pandas as pd
import stylia
from matplotlib.collections import LineCollection, PatchCollection
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.patches import Circle, PathPatch, Rectangle
from matplotlib.path import Path
from scipy.ndimage import binary_erosion
from scipy.stats import beta

from default import ATLAS_DROPPED_COPIES_FILE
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
SPLIT_INSET = 2.3  # cells (~1.3 mm): a moved dot sits this far inside its province, past its largest radius (layout)
SPLIT_GAP = 4.4  # cells (~2.5 mm): moved dots keep this far apart, so two of them never stack (layout)
DOT_EDGE_LW = 0.15  # pt, ink outline so that white dots show on the white map
#: Enrichment colours: red (8x lower than MolPort) -> white (1x) -> green (8x higher).
DOT_CMAP = LinearSegmentedColormap.from_list(
    "molport_dots", [hue("crimson"), "white", hue("lime")]
)
PROVINCE_DASH = (
    6.0,
    4.4,
)  # in units of PROVINCE_LW (matplotlib scales dashes by line width)

#: Steps in the order of scripts/25_molport_selection_tree.py: (dataset kept, atlas countries of the band's colour,
#: models). The model lists mirror the step 25 rules (config/molport_endpoints.csv); update both together.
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
ENRICH_CAP_LOG2 = 3  # enrichment saturates at 8x either way (user decision 2026-12-08)
#: Colour-key ticks, one per doubling: (position 0-100, label). Both ends read as fold changes away from MolPort.
SCALE_TICKS = tuple(
    (50 + 50 * k / ENRICH_CAP_LOG2, f"{2 ** abs(k)}\u00d7")
    for k in range(-ENRICH_CAP_LOG2, ENRICH_CAP_LOG2 + 1)
)
_HALF_TICKS = tuple(
    (50 + 50 * k, f"{2 ** abs(k):.1f}\u00d7".replace(".0", ""))
    for k in (-1, -0.5, 0, 0.5, 1)
)
#: Metrics compared on 2026-12-15 (user: "do versions for everything"). Each maps a column to 0-1 with 0.5 at
#: MolPort's level: (title, colour-key ticks). Binary filters use the flagged-share fold (``tail_fold``) in every
#: metric except ``mean_pct``.
METRICS = {
    "tail_fold": (
        "Fold change of the share in MolPort's top 10% (capped at 8\u00d7)",
        SCALE_TICKS,
    ),
    "tail_fold_ci": (
        "Top-10% fold, the end of its 95% confidence interval nearest 1\u00d7 (1\u00d7 if the interval includes it)",
        SCALE_TICKS,
    ),
    "log_odds": (
        "Odds ratio of being in MolPort's top 10% (pseudocount 0.5, capped at 8\u00d7)",
        SCALE_TICKS,
    ),
    "hybrid": (
        "Mean MolPort percentile; binary filters: flagged-share fold",
        tuple((v, f"{v / 100:g}") for v in (0, 25, 50, 75, 100)),
    ),
    "mean_pct": (
        "Mean MolPort percentile, every column",
        tuple((v, f"{v / 100:g}") for v in (0, 25, 50, 75, 100)),
    ),
    "median": (
        "Fold change of the share above MolPort's median (capped at 2\u00d7)",
        _HALF_TICKS,
    ),
    "net_shift": (
        "Top 10% share minus bottom 10% share, against MolPort's",
        tuple(
            (50 + 50 * k, f"{k:+g}".replace("+0", "0")) for k in (-1, -0.5, 0, 0.5, 1)
        ),
    ),
}
SCALE_BOTTOM = 56.9  # mm, flat bottom of the colour key (labels below it)
DOT_EXPONENT = 1.0  # dot diameter grows with the distance from 0.5 to this power: linear in log2 fold (user, 2026-12-15; was 2.0, a concave key)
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


def enrichment_value(share, share_molport):
    """Map a share against MolPort's share to 0-1: 0.5 at 1x, 0 and 1 at the cap (log2 fold, symmetric).

    The share is the share of a dataset in MolPort's top 10% of a continuous column, or its flagged share for a
    binary filter (step 25). Higher means enriched in the tail; no direction is applied (2026-12-15).
    """
    if not share_molport > 0 or np.isnan(share):
        return 0.5
    fold = np.log2(max(share, 1e-9) / share_molport)
    return 0.5 + float(np.clip(fold, -ENRICH_CAP_LOG2, ENRICH_CAP_LOG2)) / (
        2 * ENRICH_CAP_LOG2
    )


def _fold(share, base, cap):
    if not base > 0 or np.isnan(share):
        return 0.5
    fold = np.log2(max(share, 1e-9) / base)
    return 0.5 + float(np.clip(fold, -cap, cap)) / (2 * cap)


CI_LEVEL = 0.95  # conventional; exact (Clopper-Pearson) binomial interval of a set's share (tail_fold_ci)


def supported_share(share, n, base):
    """The share nearest ``base`` within the set's ``CI_LEVEL`` binomial interval (``base`` if it lies inside).

    Applied the same way to enrichment and depletion: a fold the set is too small to support shrinks to 1x.
    """
    if np.isnan(share) or not n:
        return share
    k = round(share * n)
    a = (1 - CI_LEVEL) / 2
    lo = beta.ppf(a, k, n - k + 1) if k > 0 else 0.0
    hi = beta.ppf(1 - a, k + 1, n - k) if k < n else 1.0
    return float(np.clip(base, lo, hi))


def column_value(row, base, metric):
    """One column's value on 0-1 (0.5 = MolPort) under ``metric`` (see ``METRICS``).

    ``row`` and ``base`` are rows of step 25's tree percentiles for the dataset and for MolPort.
    """
    binary = not np.isnan(row["flag_share"])
    if metric == "mean_pct":
        if np.isnan(
            row["mean_percentile"]
        ):  # the pooled any-class row has no percentile
            return _fold(row["flag_share"], base["flag_share"], ENRICH_CAP_LOG2)
        return float(row["mean_percentile"])
    if metric == "tail_fold_ci":
        key = "flag_share" if binary else "tail_share"
        share = supported_share(row[key], row["n"], base[key])
        return _fold(share, base[key], ENRICH_CAP_LOG2)
    if binary:
        return _fold(row["flag_share"], base["flag_share"], ENRICH_CAP_LOG2)
    if metric == "tail_fold":
        return _fold(row["tail_share"], base["tail_share"], ENRICH_CAP_LOG2)
    if metric == "log_odds":
        n, nb = row["n"], base["n"]
        k, kb = row["tail_share"] * n, base["tail_share"] * nb
        odds = (k + 0.5) / (n - k + 0.5)
        odds_b = (kb + 0.5) / (nb - kb + 0.5)
        return _fold(odds, odds_b, ENRICH_CAP_LOG2)
    if metric == "hybrid":
        return float(row["mean_percentile"])
    if metric == "median":
        return _fold(row["median_share"], base["median_share"], 1)
    if metric == "net_shift":
        net = row["tail_share"] - row["bottom_share"]
        net_b = base["tail_share"] - base["bottom_share"]
        return float(np.clip(0.5 + (net - net_b) / 2, 0, 1))
    raise ValueError(f"unknown metric {metric}")


def tile_values(percentiles, members, tiles, metric="tail_fold"):
    """Per dataset, the mean enrichment value of the pipeline columns in each atlas tile.

    Each column is a log2 enrichment against MolPort (:func:`enrichment_value`), not turned by direction
    (user decision 2026-12-15): continuous columns by their share in MolPort's top 10%, binary filters by
    their flagged share. A merged
    model with a pooled row (a column not on the atlas, such as step 25's any-class row) takes its
    dot from that row alone.

    Parameters
    ----------
    percentiles : pandas.DataFrame
        Step 25's ``25_tree_percentiles.csv`` (dataset, column, direction, flag_share, tail_share).
    members : pandas.DataFrame
        Step 20's ``20_tile_members.csv`` (endpoint ``model:column``, tile, province).
    tiles : pandas.DataFrame
        Step 20's ``20_tiles.csv`` (tile, province: where the tile sits on the map).

    Returns
    -------
    dict
        ``{dataset: {key: value}}``. The key is the tile, or ``<tile>@<province>`` for the pipeline columns of
        a mixed tile whose own province is not the tile's (see :func:`split_anchors`); the columns of
        ``DOT_MERGE_MODELS`` share one key, ``merged:<model>``.
    """
    df = _keyed(percentiles, members, tiles)
    base = (
        df[df["dataset"] == "molport_data"]
        .drop_duplicates("column")
        .set_index("column")
    )
    df["value"] = [
        column_value(r, base.loc[r["column"]], metric) for _, r in df.iterrows()
    ]
    means = df.groupby(["dataset", "tile"])["value"].mean()
    return {ds: grp.droplevel(0).to_dict() for ds, grp in means.groupby(level=0)}


def _keyed(percentiles, members, tiles):
    """Tree percentiles with each column's dot key in ``tile`` (merged models pooled, mixed tiles split)."""
    df = _with_tiles(percentiles, members, tiles)
    merged = df["model"].isin(DOT_MERGE_MODELS)
    pooled = merged & df["tile"].isna()
    pooled_models = set(df.loc[pooled, "model"])
    df = df[~(merged & ~pooled & df["model"].isin(pooled_models))].copy()
    merged = df["model"].isin(DOT_MERGE_MODELS)
    df.loc[merged, "tile"] = "merged:" + df.loc[merged, "model"]
    return df


#: Steps that start from each dataset (the tree of step 25): their filters are drawn in front on that map too.
NEXT_STEPS = {
    "molport_data": "a",
    "molport_a": "bc",
    "molport_ac": "d",
    "molport_acd": "ef",
}


def used_keys(percentiles, members, tiles):
    """Per dataset, the dot keys holding a column that the step leading to it, or a step leaving it, filters on.

    The step leading to a dataset is its name's last letter (``molport_acde`` -> e); the steps leaving it are
    ``NEXT_STEPS`` (user, 2026-12-15). Step 25 records each column's steps.

    Returns
    -------
    dict
        ``{dataset: set of keys}``.
    """
    df = _keyed(percentiles, members, tiles).drop_duplicates(["column", "tile"])
    out = {}
    for ds in percentiles["dataset"].unique():
        steps = set(NEXT_STEPS.get(ds, "")) | (
            set() if ds == "molport_data" else {ds[-1]}
        )
        hit = (
            df["steps"]
            .fillna("")
            .str.split(";")
            .apply(lambda v, s=steps: bool(s & set(v)))
        )
        out[ds] = set(df.loc[hit, "tile"])
    return out


def _with_tiles(percentiles, members, tiles=None):
    """Attach each column's tile; with ``tiles``, a column whose province is not its tile's gets ``<tile>@<province>``.

    A mixed tile sits in the province of most of its weight, so a column of another province would otherwise be
    drawn in the wrong region (eos18ie *S. aureus* in a Gram-negative tile; user, 2026-12-15).
    """
    df = percentiles.copy()
    df["model"] = df["column"].str.split("_v").str[0]
    df["endpoint"] = df["column"].str.replace(r"_v\d+__", ":", regex=True)
    # A filter column left off the atlas as a copy is drawn at the tile of the column it copies.
    dropped = pd.read_csv(
        os.path.join(
            os.path.dirname(__file__), "..", "config", ATLAS_DROPPED_COPIES_FILE
        ),
        comment="#",
    ).dropna(subset=["copy_of"])
    df["endpoint"] = df["endpoint"].replace(
        dict(zip(dropped["endpoint"], dropped["copy_of"]))
    )
    df = df.merge(members[["endpoint", "tile", "province"]], on="endpoint", how="left")
    unplaced = df["tile"].isna() & ~df["model"].isin(DOT_MERGE_MODELS)
    missing = df.loc[unplaced, "column"].unique()
    if len(missing):
        raise ValueError(f"pipeline columns not on the atlas: {list(missing)}")
    if tiles is not None:
        home = df["tile"].map(tiles.set_index("tile")["province"])
        away = df["tile"].notna() & (df["province"] != home)
        df.loc[away, "tile"] = df.loc[away, "tile"] + "@" + df.loc[away, "province"]
    return df


def split_anchors(keys, anchors, label_province, provinces, res):
    """Anchor of each ``<tile>@<province>`` key: the pixel of that province nearest to the tile's anchor.

    Only pixels at least ``SPLIT_INSET`` cells inside the province are used, so the border does not cross the dot
    (falls back to the whole province if it is thinner than that), and at least ``SPLIT_GAP`` cells from a dot
    already moved, so that two moved dots do not stack.

    Parameters
    ----------
    keys : iterable of str
        Dot keys, as :func:`tile_values` returns them; only those with ``@`` are placed.
    anchors : dict
        ``{tile: (x, y)}`` in cell units (:func:`plots_atlas_circles.tile_anchors`).
    label_province : numpy.ndarray
        Province index per raster pixel.
    provinces : list
        ``(country, province)`` per province index.
    res : int
        Raster pixels per cell.

    Returns
    -------
    dict
        ``{key: (x, y)}`` in cell units.
    """
    out = {}
    for key in sorted(k for k in keys if "@" in k):
        tile, province = key.split("@", 1)
        index = [i for i, (_, p) in enumerate(provinces) if p == province]
        mask = np.isin(label_province, index)
        inner = binary_erosion(mask, iterations=max(1, round(SPLIT_INSET * res)))
        ys, xs = np.nonzero(inner if inner.any() else mask)
        if not len(xs) or tile not in anchors:
            continue
        ax, ay = anchors[tile]
        px, py = (xs + 0.5) / res, (ys + 0.5) / res
        free = np.ones(len(px), dtype=bool)
        for qx, qy in out.values():
            free &= (px - qx) ** 2 + (py - qy) ** 2 >= SPLIT_GAP**2
        if free.any():
            px, py = px[free], py[free]
        j = np.argmin((px - ax) ** 2 + (py - ay) ** 2)
        out[key] = (float(px[j]), float(py[j]))
    return out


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
    """The step 25 selection tree as blank atlas maps joined by bands."""

    def __init__(
        self,
        geo,
        counts,
        anchors,
        values,
        used=None,
        ax=None,
        cells=(2, 6),
        metric="tail_fold",
        file_name=None,
    ):
        BasePlot.__init__(self, ax=ax, cells=cells)
        self.name = file_name or "28_molport_pipeline"
        self._ticks = METRICS[metric][1]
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
            self._map(
                _x(col),
                _y(row),
                values.get(dataset, {}),
                (used or {}).get(dataset, set()),
            )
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

    def _map(self, x, y, values, used=frozenset()):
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
        # Filters of the step leading here and of the steps leaving here in front, the rest behind, all with the same
        # solid outline. Within each, biggest first, so that small dots stay visible where dots touch (user, 2026-12-15).
        for front in (False, True):
            tiles = [t for t in values if t in self._anchors and (t in used) == front]
            tiles.sort(key=lambda t: -abs(values[t] - 0.5))
            if not tiles:
                continue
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
                    zorder=6 if front else 5,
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
        # One tick per doubling of the enrichment, as on the fifteen-map panel's colour key.
        for ticks, length in ((self._ticks, 0.8),):
            for t, _ in ticks:
                x = x0 + (x1 - x0) * t / 100
                canvas.plot(
                    [x, x],
                    [yb, yb + length],
                    color=INK,
                    linewidth=FRAME_LW,
                    solid_capstyle="butt",
                    zorder=3,
                )
        for t, label in self._ticks:
            x = x0 + (x1 - x0) * t / 100
            canvas.text(
                x, yb + 1.0, label, fontsize=FONT, ha="center", va="top", color=INK
            )
        for x, text, ha in ((x0 - 1.5, "Lower", "right"), (x1 + 1.5, "Higher", "left")):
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
