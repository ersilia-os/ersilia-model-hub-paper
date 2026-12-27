"""The E. coli endpoint map (step 12): one dot per endpoint, placed by how much their top sets overlap.

Two endpoints that pick out many of the same compounds sit close together. Reading the figure:

- **position** — classical MDS (PCoA) of ``1 - s / (2N - s)``, where ``s`` is the number of
  compounds two endpoints share among their top ``N``. Only distances between dots mean anything;
  the axes carry no unit and are drawn without ticks;
- **marker** — a small black shape at the centre of each dot, one shape per model (every ring is
  black; the model colours and the cross on the ``eos5eya`` consensus were removed 2026-12-02);
- **fill colour** — the share of the endpoint's top ``N`` that resembles a known antibiotic;
- **dot area** — the endpoint's training-set size, on a log scale. The ``eos5eya`` consensus uses the
  unique compounds across its sub-models (set in the config); an endpoint left without a size falls
  back to the arithmetic mean of its model's other endpoints;

The whole figure is one 45 x 45 mm panel: the legends and the colour bar sit inside the map, in
the corners the layout leaves empty, at the stylia legend size (6 pt); model labels on the map are 5 pt.

Each dot is a filled disc with a ring of its model's colour around it, no gap between them. They
are drawn as ``Circle`` patches rather than as scatter markers, in data units, so the axes keep an
equal aspect ratio and the dot sizes follow the physical scale of the panel.
"""

import os

import matplotlib
import matplotlib.colors as mcolors
import matplotlib.pyplot as plt
import numpy as np
import stylia
from matplotlib.cm import ScalarMappable
from matplotlib.lines import Line2D
from matplotlib.patches import Circle

from default import (
    ECOLI_MAP_AREA_MAX,
    ECOLI_MAP_AREA_MIN,
    ECOLI_MAP_AREA_POWER,
    ECOLI_MAP_DOT_SCALE,
    ECOLI_MAP_EDGE_BOW,
    ECOLI_MAP_EDGE_STRONG_MIN,
    ECOLI_MAP_LOG_MAX,
    ECOLI_MAP_LOG_MIN,
    ECOLI_MAP_SIZE_KEY,
    RANDOM_SEED,
)
from plotting_base import BasePlot
from plotting_colors import (
    ECOLI_MAP_EDGE_COLOR,
    ECOLI_MAP_EDGE_STRONG_COLOR,
    ECOLI_MAP_FILL_STOPS,
    ECOLI_MAP_RING_COLOR,
    hue,
)

#: Footprint in cells (rows, cols). The map is declared 1.53 x 1.53 so that it SAVES at 45 x 45 mm: the
#: declared size is the figure canvas, and the saved page is the canvas minus what the axes margins leave
#: unused (see _TightSaveMixin).
ECOLI_MAP_CELLS = (1.5, 1.5)

# Dot drawing, points, at the scale the dot areas were designed for; multiplied by
# ``ECOLI_MAP_DOT_SCALE`` where used.
# Label placement (axes fractions). A label box is about this big at 5 pt; it must keep ``_LABEL_MARGIN``
# from dots and other labels, a line must keep ``_LINE_CLEARANCE`` from every other dot, and the places
# are taken from a band ``_RING_BAND`` wide round the preferred ring radius.
_LABEL_HALF_H = 0.027  # half the height of a label box (axes fraction)
_LABEL_PAD = 0.006  # what the box adds to each side of its text
_LABEL_MARGIN = 0.008
_LINE_CLEARANCE = 0.008
_CLOUD_MARGIN = 0.02  # a label keeps this far from the region the dots occupy (~1.8 mm)
_RING_BAND = 0.18
# A line is at least _MIN_LINE long between the label box and the dot (~1.8 mm).
_MIN_LINE = 0.04
# Weight of the squared distance to the ring radius, against line length.
_RING_PULL = 2.0
# Two labels are at least this far apart as seen from the centre.
_MIN_ANGLE = np.radians(24)
_KEEP = 40  # candidate places kept per model
_THIN = 0.04  # candidate places closer than this are thinned to the cheapest
# Where labels must not go: the size key (bottom left) and the colour bar (top right), as
# ((x0, y0), (x1, y1)) in axes fractions.
_KEEP_OUT = (
    (np.array([0.02, 0.02]), np.array([0.60, 0.15])),
    (np.array([0.60, 0.84]), np.array([0.99, 0.99])),
)
# The colour-bar legend sits top right (user-directed, 2026-12-07; it shared the bottom line with the
# size key before): the label's centre line and the bar's centre line, axes fractions.
# The label is then moved onto the first row of the models legend (eos5eya), and the bar with it
# (user-directed, 2026-12-07), so _FILL_Y only applies when that legend is empty.
_FILL_Y, _BAR_Y = 0.972, 0.920
# The size key, bottom left: its centre line (where it sat when it was centred on the colour bar), where
# it starts, and the gap between items.
_KEY_Y = 0.086
_ROW_X0, _ROW_GAP = 0.03, 0.012
_BAR_RIGHT = 0.065  # the colour bar ends this far from the right edge, so its last tick label fits
_BAR_H, _BAR_W = 0.026, 0.26
_EDGE_CLEARANCE = (
    0.0015  # a line keeps this far (data units) from every dot it does not join
)
_EDGE_MAX_BOW = (
    0.8  # the widest arc tried, as a fraction of the line's length (control offset)
)
# Lines between endpoints, by the number of compounds shared: light grey above ECOLI_MAP_EDGE_MIN,
# dark grey above ECOLI_MAP_EDGE_STRONG_MIN.
_EDGE_STYLE = {"color": ECOLI_MAP_EDGE_COLOR, "lw": 0.3, "alpha": 0.7}
_EDGE_STRONG_STYLE = {"color": ECOLI_MAP_EDGE_STRONG_COLOR, "lw": 0.4, "alpha": 0.9}
_RING_LW = 0.6  # outline of every dot (was 1.1 until 2026-12-02)
_NO_TOUCH_GAP_PT = 1.5  # minimum gap between two dots after the layout is nudged
_MARKER_PT = 2.0  # marker size inside every dot, points (the smallest dot is ~2.6 pt across)
#: One marker per model, in the legend order (user-directed, 2026-12-02): star, triangle, circle, plus
#: and X as listed, then a diamond, a square and a 4-point star (my choice for the last three).
#: Size factor for shapes that look heavier than the rest at the same marker size.
_MARKER_SCALE = {"D": 0.75, "s": 0.85}
_MODEL_MARKERS = ("*", "^", "o", "P", "X", "D", "s", (4, 1, 0))
_VIEW_PAD = 0.72  # half-width of the view as a fraction of the data range
# Moves the data right and up, away from the legends in the corners (fraction of
# the half-view; positive = right, up).
_VIEW_SHIFT = (0.2, 0.05)
_CONSENSUS_SUFFIX = ":consensus_score"
#: Resolution text is measured at. stylia saves at 600 dpi; at matplotlib's default 100 dpi a 6 pt label
#: measures ~7% narrower than it prints ("Train size" 24.3 vs 25.9 pt), so gaps sized from the
#: measurement closed up in the saved file.
_MEASURE_DPI = 600
#: Least gap between a dot and a legend, points. The view is fitted so that every dot keeps it.
_LEGEND_CLEARANCE_PT = 1.5
#: How far the fitted view may zoom out (multiple of ``view_pad``) and shift (fraction of the half-view).
_FIT_MAX_ZOOM, _FIT_MAX_SHIFT = 1.6, 0.6
_CROSS = 0.62  # half-length of the cross on the consensus dot, as a fraction of the disc radius

# Axes placement, inches. Placed by hand (``add_axes``) so ``tight_layout`` cannot resize the map:
# its size sets the scale at which dot areas (points) meet the layout (data units).
_LEFT_IN, _BOTTOM_IN, _TOP_IN, _RIGHT_IN = 0.03, 0.03, 0.03, 0.03
# Margin kept around the content when saving, inches. matplotlib's 0.1 inch would add ~5 mm to a
# 45 mm panel; the metadata panels use the same smaller value (``plots_metadata._TIGHT_PAD_IN``).
_SAVE_PAD_IN = 0.03


# Mathtext (the 10^2 and 10^6 of the size key) would otherwise be set in DejaVu Sans. A text takes its
# mathtext font when it is created, so this is set while the key is drawn, and again when saving.
_MATHTEXT_ARIAL = {"mathtext.fontset": "custom", "mathtext.rm": "Arial", "mathtext.default": "regular"}


class _TightSaveMixin:
    """``BasePlot.save`` with the small margin above, into ``png/`` and ``pdf/`` like every panel."""

    def save(self, output_dir):
        if not self.is_available:
            return
        png_dir = os.path.join(output_dir, "png")
        pdf_dir = os.path.join(output_dir, "pdf")
        os.makedirs(png_dir, exist_ok=True)
        os.makedirs(pdf_dir, exist_ok=True)
        plt.figure(self.fig.number)
        with matplotlib.rc_context({"savefig.pad_inches": _SAVE_PAD_IN, **_MATHTEXT_ARIAL}):
            stylia.save_figure(os.path.join(png_dir, self.name + ".png"))
            stylia.save_figure(os.path.join(pdf_dir, self.name + ".pdf"))
        plt.close(self.fig)


def dot_area(n_compounds):
    """Dot area (points squared) for a training set of ``n_compounds``, before ``ECOLI_MAP_DOT_SCALE``."""
    f = (np.log10(np.asarray(n_compounds, dtype=float)) - ECOLI_MAP_LOG_MIN) / (
        ECOLI_MAP_LOG_MAX - ECOLI_MAP_LOG_MIN
    )
    return ECOLI_MAP_AREA_MIN + (ECOLI_MAP_AREA_MAX - ECOLI_MAP_AREA_MIN) * np.clip(
        f, 0, 1
    ) ** (ECOLI_MAP_AREA_POWER)


#: Colour bar title. "Abx" is the usual short form of antibiotic; the caption spells it out.
_FILL_LABEL = "Abx-like fraction"


def fill_scale():
    """Colour map, norm and bin edges for the fill: ten 0.1 bins covering the whole 0 to 1 range.

    The range is fixed, not set from the data, so the scale reads the same whatever the endpoints
    are (the highest share in the current data is 0.81, so the top bin is empty).
    """
    bounds = np.round(np.arange(0, 1.0 + 1e-9, 0.1), 1)
    cmap = mcolors.LinearSegmentedColormap.from_list(
        "antibiotic_resemblance", list(ECOLI_MAP_FILL_STOPS)
    ).resampled(len(bounds) - 1)
    return cmap, mcolors.BoundaryNorm(bounds, cmap.N), bounds


def _hand_drawn(a, b, rng, others, radii, points=60, best_effort=False):
    """A gentle arc from a to b that passes over no other dot, or ``None`` if there is none.

    With ``best_effort`` a line with no clear curve is not left out: the curve that runs under the
    other dots the least (summed overlap depth) is returned instead. The caller counts those lines
    from the ``None`` it would otherwise get.

    A quadratic Bezier curve whose control point is the midpoint moved sideways. The side and the
    amount of the first try come from ``rng``, so a line differs from its neighbours but the figure is
    the same on every run. If that curve touches another dot (``others``, centres, with their
    ``radii`` in the same units, plus ``_EDGE_CLEARANCE``), larger bows on either side are tried, up to
    ``_EDGE_MAX_BOW``; without ``best_effort`` a line with no clear curve is left out.
    """
    a, b = np.asarray(a, dtype=float), np.asarray(b, dtype=float)
    low, high = ECOLI_MAP_EDGE_BOW
    chord = b - a
    normal = np.array([-chord[1], chord[0]])
    t = np.linspace(0, 1, points)[:, None]

    def curve(bow):
        control = (a + b) / 2 + normal * bow
        return (1 - t) ** 2 * a + 2 * (1 - t) * t * control + t**2 * b

    def clear(c):
        d = np.linalg.norm(c[None, :, :] - others[:, None, :], axis=2).min(axis=1)
        return bool((d > radii + _EDGE_CLEARANCE).all())

    side = rng.choice([-1, 1])
    tries = [side * rng.uniform(low, high)]
    for amount in np.linspace(low, _EDGE_MAX_BOW, 12):
        tries += [side * amount, -side * amount]
    for bow in tries:
        c = curve(bow)
        if clear(c):
            return c[:, 0], c[:, 1]
    if not best_effort:
        return None

    def overlap(c):
        d = np.linalg.norm(c[None, :, :] - others[:, None, :], axis=2).min(axis=1)
        return float(np.clip(radii + _EDGE_CLEARANCE - d, 0, None).sum())

    c = min((curve(bow) for bow in tries), key=overlap)
    return c[:, 0], c[:, 1]


def _text_color(box_color):
    """White text on a dark box, black on a light one (relative luminance above 0.55)."""
    r, g, b = mcolors.to_rgb(box_color)
    lin = [
        c / 12.92 if c <= 0.03928 else ((c + 0.055) / 1.055) ** 2.4 for c in (r, g, b)
    ]
    return (
        "black"
        if 0.2126 * lin[0] + 0.7152 * lin[1] + 0.0722 * lin[2] > 0.55
        else "white"
    )


def _decade_label(n):
    """Mathtext such as ``$10^{4}$`` (the default font lacks most Unicode superscripts)."""
    return f"$10^{{{round(np.log10(n))}}}$"


class EcoliEndpointMapPlot(_TightSaveMixin, BasePlot):
    """The map. See the module docstring for what each visual channel carries.

    Parameters
    ----------
    xy : numpy.ndarray
        ``(n, 2)`` layout coordinates from ``eval_endpoint_map.classical_mds``.
    labels : list of str
        Endpoint labels ``model:column``, in the order of ``xy``.
    fraction : numpy.ndarray
        Share of each endpoint's top set that resembles a known antibiotic (0 to 1).
    training_size : numpy.ndarray
        Training-set size of each endpoint; NaN where the endpoint has none of its own.
    view_pad, view_shift : float, tuple of float
        Half-width of the view as a fraction of the data range, and how far the data are moved
        (fraction of the half-view; positive = right, up). Layouts differ in where they leave
        room, so each is given the pair that keeps the legends clear of its dots.
    rotation : float
        Degrees to turn the layout (counter-clockwise) before it is drawn; distances are unchanged.
    shared, edge_min : pandas.DataFrame, float, optional
        ``(n, n)`` number of compounds two endpoints share in their top sets, and the number above
        which a grey line joins them. No lines if either is missing.
    callout_adjust : dict, optional
        ``{model_id: {"place": (x, y), "shift": (dx, dy), "target": "largest"}}``: after the labels
        are placed, put that model's label at ``(x, y)`` or move it by ``(dx, dy)`` (axes fraction)
        and/or point it to the model's endpoint with the biggest dot ("largest") or the one nearest to
        the label ("nearest"). For fixing a single label by eye; the automatic rules are not re-checked.
    callout_ring : tuple, optional
        ``(model_ids, (cx, cy), radius)``: name each model on a label, the labels placed
        round ``(cx, cy)`` at about that radius (axes fraction); the places are free within a band
        round the ring, not on a circle. They are chosen so that the labels do not overlap each other
        or any dot, every line is at least ``_MIN_LINE`` long, no two labels are closer than 30 degrees as seen from the centre, no line crosses a
        dot, a label or another line, and the lines' total length is minimal. A model named this way is left out of the models legend.
    """

    def __init__(
        self,
        xy,
        labels,
        fraction,
        training_size,
        cells=ECOLI_MAP_CELLS,
        name="12_ecoli_endpoint_map",
        view_pad=_VIEW_PAD,
        view_shift=_VIEW_SHIFT,
        rotation=0.0,
        callout_ring=None,
        callout_adjust=None,
        shared=None,
        edge_min=None,
    ):
        super().__init__(ax=None, cells=cells)
        self.name = name
        self.fig.set_dpi(_MEASURE_DPI)
        self.fig.axes[0].remove()
        n = len(labels)
        models = [lab.split(":")[0] for lab in labels]
        # Every ring is black (user-directed, 2026-12-02); the models legend gives the endpoint counts.
        models_all = list(dict.fromkeys(models))
        self._ring_color = {m: ECOLI_MAP_RING_COLOR for m in models_all}
        # One marker per model, handed out in the order of the legend (most endpoints first).
        by_count = sorted(models_all, key=lambda m: (-models.count(m), m))
        if len(by_count) > len(_MODEL_MARKERS):
            raise ValueError("more models than markers")
        self._marker = dict(zip(by_count, _MODEL_MARKERS))
        consensus = np.array([lab.endswith(_CONSENSUS_SUFFIX) for lab in labels])
        sizes = self._areas(models, training_size) * ECOLI_MAP_DOT_SCALE**2
        fig_w, fig_h = self.fig.get_size_inches()
        side_w = fig_w - _LEFT_IN - _RIGHT_IN
        side_h = fig_h - _BOTTOM_IN - _TOP_IN
        side = min(side_w, side_h)
        self.ax = ax = self.fig.add_axes(
            [_LEFT_IN / fig_w, _BOTTOM_IN / fig_h, side / fig_w, side / fig_h]
        )

        ax.set_xlim(0, 1)
        ax.set_ylim(0, 1)
        ax.set_aspect("equal")
        ax.axis("off")  # no frame, ticks or axis labels (user-directed): positions carry no unit

        # The legends go in first: they sit in axes coordinates, so they do not depend on the view,
        # and the view is then fitted around them (2026-12-06; the hand-set view stopped clearing the
        # model legend once the v1 eos5eya consensus moved the eos5nqn dots).
        cmap, norm, bounds = fill_scale()
        self._cmap = cmap
        named = set(callout_ring[0]) if callout_ring is not None else set()
        before = set(ax.get_children())
        top_row_y = self._legends(models, consensus, named_on_map=named)
        with matplotlib.rc_context(_MATHTEXT_ARIAL):
            self._key_and_bar(norm, bounds, side * 72, top_row_y)
        keep_out = self._legend_boxes(before)

        xy = np.asarray(xy, dtype=float)
        xy = xy - xy.mean(axis=0)
        xy = xy / np.linalg.norm(xy)
        theta = np.radians(rotation)  # a layout is only defined up to rotation: turn it freely
        xy = xy @ np.array([[np.cos(theta), np.sin(theta)], [-np.sin(theta), np.cos(theta)]])
        half, mid = self._fit_view(xy, sizes, side * 72, view_pad, view_shift, keep_out)
        ax.set_xlim(mid[0] - half, mid[0] + half)
        ax.set_ylim(mid[1] - half, mid[1] + half)

        unit_per_pt = 2 * half / (side * 72)
        xy = self._nudge(xy, sizes, unit_per_pt)

        # Grey lines between endpoints that share more than ``edge_min`` of their top compounds, dark
        # grey above ``ECOLI_MAP_EDGE_STRONG_MIN``; all under the dots, the dark ones on top.
        self.n_edges = 0
        self.n_tiers = [0, 0]  # lines per tier: light grey, dark grey
        if shared is not None and edge_min is not None:
            vals = shared.to_numpy(dtype=float)
            rng = np.random.default_rng(RANDOM_SEED)
            radii = np.sqrt(sizes) / 2 * unit_per_pt  # data units
            self.n_skipped = 0  # lines left out: none since lines are always drawn
            self.n_forced = 0  # lines drawn over another dot because no arc was clear
            for i in range(n):
                for j in range(i + 1, n):
                    if vals[i, j] > edge_min:
                        keep = np.arange(n) != i
                        keep &= np.arange(n) != j
                        line = _hand_drawn(xy[i], xy[j], rng, xy[keep], radii[keep])
                        if line is None:
                            # No clear arc: draw the one that runs under the fewest dots rather than
                            # leaving the pair out (user-directed, 2026-12-15). Its own generator keeps
                            # the arcs of every other line the same as before.
                            self.n_forced += 1
                            line = _hand_drawn(
                                xy[i], xy[j], np.random.default_rng(RANDOM_SEED + i * n + j),
                                xy[keep], radii[keep], best_effort=True,
                            )
                        tier = int(vals[i, j] > ECOLI_MAP_EDGE_STRONG_MIN)
                        style = (_EDGE_STYLE, _EDGE_STRONG_STYLE)[tier]
                        ax.plot(*line, **style, zorder=1 + 0.5 * tier)
                        self.n_edges += 1
                        self.n_tiers[tier] += 1

        fills = cmap(norm(fraction))
        for i in range(n):
            self._draw_dot(
                xy[i], sizes[i], fills[i], models[i], bool(consensus[i]), unit_per_pt
            )

        if callout_ring is not None:
            self._callout_ring(
                callout_ring, models, sizes, xy, side * 72, callout_adjust or {}
            )
        self.xy = xy

    def _legend_boxes(self, before):
        """Boxes (axes fractions, ``(x0, y0, x1, y1)``) of everything drawn on the axes since
        ``before``: the model legend, the size key and the colour bar with its labels."""
        ax = self.ax
        renderer = self.fig.canvas.get_renderer()
        ab = ax.get_window_extent(renderer)
        extents = [a.get_window_extent(renderer) for a in ax.get_children()
                   if a not in before and a.get_visible() and hasattr(a, "get_window_extent")]
        extents += [c.get_tightbbox(renderer) for c in ax.child_axes]
        return [((b.x0 - ab.x0) / ab.width, (b.y0 - ab.y0) / ab.height,
                 (b.x1 - ab.x0) / ab.width, (b.y1 - ab.y0) / ab.height)
                for b in extents if b.width > 0 and b.height > 0]

    def _fit_view(self, xy, sizes, axes_pt, view_pad, view_shift, keep_out):
        """``(half, mid)`` of the view: the requested ``view_pad`` / ``view_shift`` when every dot
        then clears the legends by ``_LEGEND_CLEARANCE_PT`` and stays inside the axes; otherwise the
        least zoom-out, and at that zoom the shift nearest the requested one, that does.

        Dot radii are in points, so in axes fractions they do not depend on the view. Positions are
        checked after :meth:`_nudge`, which depends on the zoom only: at a zoomed-out view the dots
        crowd and the nudge can move one by more than the clearance.
        """
        span = np.ptp(xy, axis=0).max()
        centre = (xy.max(0) + xy.min(0)) / 2
        r = (np.sqrt(sizes) / 2 + _LEGEND_CLEARANCE_PT) / axes_pt
        want = np.array(view_shift, dtype=float)

        def clear(pad, shifts):
            """Which of ``shifts`` (k x 2) leave every dot clear, at zoom ``pad``."""
            half = pad * span
            nudged = self._nudge(xy, sizes, 2 * half / axes_pt)
            frac = (nudged[None] - centre + shifts[:, None] * half + half) / (2 * half)  # k x n x 2
            ok = ((frac - r[None, :, None] >= 0) & (frac + r[None, :, None] <= 1)).all(axis=(1, 2))
            for x0, y0, x1, y1 in keep_out:
                dx = np.clip(frac[..., 0], x0, x1) - frac[..., 0]
                dy = np.clip(frac[..., 1], y0, y1) - frac[..., 1]
                ok &= (dx**2 + dy**2 >= r[None] ** 2).all(axis=1)
            return ok

        def view(pad, shift):
            half = pad * span
            return half, centre - shift * half

        if clear(view_pad, want[None])[0]:
            return view(view_pad, want)
        grid = np.linspace(-_FIT_MAX_SHIFT, _FIT_MAX_SHIFT, 61)
        shifts = np.stack(np.meshgrid(grid, grid), -1).reshape(-1, 2)
        for pad in np.arange(view_pad, view_pad * _FIT_MAX_ZOOM, 0.005):
            ok = clear(pad, shifts)
            if ok.any():
                best = shifts[ok][np.argmin(np.linalg.norm(shifts[ok] - want, axis=1))]
                print(f"[ecoli-map] view refitted to clear the legends: view_pad {pad:.3f} "
                      f"(asked {view_pad}), view_shift ({best[0]:.2f}, {best[1]:.2f}) "
                      f"(asked ({want[0]}, {want[1]}))")
                return view(pad, best)
        print("[ecoli-map] WARNING: no view clears the legends; keeping the requested one")
        return view(view_pad, want)

    @staticmethod
    def _areas(models, training_size):
        """Dot areas; an endpoint without a training set takes the mean size of its model's others."""
        size = np.asarray(training_size, dtype=float).copy()
        for i in np.flatnonzero(np.isnan(size)):
            others = [
                size[k]
                for k, m in enumerate(models)
                if m == models[i] and not np.isnan(size[k])
            ]
            if not others:
                raise ValueError(
                    f"endpoint {i} has no training size and its model has no other"
                )
            size[i] = float(np.mean(others))
        return dot_area(size)

    @staticmethod
    def _nudge(xy, sizes, unit_per_pt):
        """Push apart dots closer than their radii plus a small gap. Cosmetic: moves a dot by a few
        points at most, so that no two touch; positions otherwise stay as the layout put them."""
        xy = xy.copy()
        n = len(xy)
        r = (
            np.sqrt(sizes) / 2 + _NO_TOUCH_GAP_PT * ECOLI_MAP_DOT_SCALE / 2
        ) * unit_per_pt
        eye = np.eye(n, dtype=bool)
        for _ in range(1000):
            delta = xy[:, None] - xy[None]
            dist = np.linalg.norm(delta, axis=-1) + np.eye(n)
            overlap = np.clip(r[:, None] + r[None] - dist, 0, None) * ~eye
            if overlap.max() < 1e-4 * r.min():
                break
            xy += 0.25 * ((overlap / dist)[..., None] * delta).sum(1)
        return xy

    def _draw_dot(self, centre, area, fill, model, is_consensus, unit_per_pt):
        radius = np.sqrt(area) / 2  # points; the ring stroke is centred on it
        ring_lw = _RING_LW * ECOLI_MAP_DOT_SCALE
        ring = self._ring_color[model]
        x, y = centre
        self.ax.add_patch(
            Circle((x, y), radius * unit_per_pt, fc=fill, ec=ring, lw=ring_lw, zorder=3)
        )
        self.ax.plot(  # the model's black marker in every dot, one size everywhere
            [x], [y], marker=self._marker[model], ms=_MARKER_PT * _MARKER_SCALE.get(self._marker[model], 1.0), mfc="black", mec="none",
            ls="", zorder=3.1,
        )

    def _callout_ring(self, callout_ring, models, sizes, xy, axes_pt, adjust):
        """Place one label per model round the layout, with short lines that stay clear of the dots.

        A label may go anywhere in a band round the layout (``radius`` from ``centre``, give or take
        ``_RING_BAND``): it need not sit on a circle. For each model and each candidate place the
        shortest line to one of the model's dots that passes over no other dot is kept. A place is
        dropped if the label box would cover a dot, or fall on the size key or the colour bar. The
        choice of one place per model is then made to minimise the lines' total length, plus a small
        pull towards the ring radius, subject to: no two label boxes overlap, no line crosses another
        line, and no line runs under another label. It is an integer program, solved exactly.

        Sets ``callout_length_mm``: the total length of the lines.
        """
        from matplotlib.path import Path
        from scipy.optimize import LinearConstraint, milp
        from scipy.sparse import lil_matrix
        from scipy.spatial import ConvexHull

        ring_models, (cx, cy), radius = callout_ring
        centre = np.array([cx, cy])
        to_axes = self.ax.transAxes.inverted().transform
        dots = to_axes(self.ax.transData.transform(xy))
        radii = np.sqrt(sizes) / 2 / axes_pt  # axes fraction

        # Each label reads ``model (number of endpoints)``; its box is as wide as that text.
        renderer = self.fig.canvas.get_renderer()
        axes_w = self.ax.get_window_extent(renderer).width
        texts, halves = [], []
        for model in ring_models:
            texts.append(f"{model} ({sum(m == model for m in models)})")
            t = self.ax.text(0, 0, texts[-1], fontsize=5, transform=self.ax.transAxes)
            width = t.get_window_extent(renderer).width / axes_w
            t.remove()
            halves.append(np.array([width / 2 + _LABEL_PAD, _LABEL_HALF_H]))

        def box_hits_dot(p, half):
            """Whether a label box centred at p would cover any dot."""
            d = np.maximum(np.abs(dots - p) - half, 0)
            return bool((np.linalg.norm(d, axis=1) < radii + _LABEL_MARGIN).any())

        def box_in_keepout(p, half):
            lo, hi = p - half - _LABEL_MARGIN, p + half + _LABEL_MARGIN
            return any((lo < k[1]).all() and (hi > k[0]).all() for k in _KEEP_OUT)

        # The region the dots occupy: the convex hull of their centres. A label box may not touch it,
        # so the labels stay outside the layout and only their lines reach in.
        hull = dots[ConvexHull(dots).vertices]
        hull_path = Path(hull)

        def box_in_cloud(p, half):
            """Whether a label box centred at p comes within ``_CLOUD_MARGIN`` of the hull."""
            lo, hi = p - half - _CLOUD_MARGIN, p + half + _CLOUD_MARGIN
            corners = np.array([lo, [hi[0], lo[1]], hi, [lo[0], hi[1]]])
            if hull_path.contains_points(corners).any():
                return True
            if ((hull >= lo) & (hull <= hi)).all(axis=1).any():
                return True
            edges = [(corners[k], corners[(k + 1) % 4]) for k in range(4)]
            return any(
                segs_cross((hull[k], hull[(k + 1) % len(hull)]), e)
                for k in range(len(hull))
                for e in edges
            )

        def seg_gap(a, b, points):
            """Distance from each of ``points`` to the segment a-b."""
            seg = b - a
            t = np.clip(((points - a) @ seg) / (seg @ seg), 0, 1)
            return np.linalg.norm(points - (a + t[:, None] * seg), axis=1)

        def seg_hits_box(a, b, p, half):
            """Whether the segment a-b passes through the label box centred at p."""
            lo, hi = p - half - _LABEL_MARGIN, p + half + _LABEL_MARGIN
            t0, t1 = 0.0, 1.0
            for k in range(2):
                d = b[k] - a[k]
                if abs(d) < 1e-12:
                    if not lo[k] <= a[k] <= hi[k]:
                        return False
                    continue
                u, v = (lo[k] - a[k]) / d, (hi[k] - a[k]) / d
                t0, t1 = max(t0, min(u, v)), min(t1, max(u, v))
            return t0 <= t1

        def angle_between(p, q):
            """Angle at the centre between the directions to p and q."""
            a, b = p - centre, q - centre
            return abs(np.arctan2(a[0] * b[1] - a[1] * b[0], a @ b))

        def visible_length(p, k, half):
            """Length of the line from the edge of the label box at p to the edge of dot k."""
            d = dots[k] - p
            to_edge = min(
                half[0] / abs(d[0]) if d[0] else np.inf,
                half[1] / abs(d[1]) if d[1] else np.inf,
            )
            return np.linalg.norm(d) * (1 - to_edge) - radii[k]

        def boxes_overlap(p, half_p, q, half_q):
            return bool((np.abs(p - q) < half_p + half_q + _LABEL_MARGIN).all())

        def segs_cross(a, b):
            def turn(p, q, r):
                return np.sign(
                    (q[0] - p[0]) * (r[1] - p[1]) - (q[1] - p[1]) * (r[0] - p[0])
                )

            return (turn(a[0], a[1], b[0]) != turn(a[0], a[1], b[1])) and (
                turn(b[0], b[1], a[0]) != turn(b[0], b[1], a[1])
            )

        # Candidate places: a grid over the band, dropped where the box would not fit.
        step = 0.015
        grid = np.arange(0.02, 0.981, step)

        def places_for(half):
            return [
                np.array([x, y])
                for x in grid
                for y in grid
                if abs(np.linalg.norm(np.array([x, y]) - centre) - radius) <= _RING_BAND
                and (np.abs(np.array([x, y]) - 0.5) + half <= 0.5 - 0.012).all()
                and not box_in_keepout(np.array([x, y]), half)
                and not box_hits_dot(np.array([x, y]), half)
                and not box_in_cloud(np.array([x, y]), half)
            ]

        cands = []  # (model index, place, target dot, length, cost)
        for i, model in enumerate(ring_models):
            members = [k for k, m in enumerate(models) if m == model]
            tweak = adjust.get(model, {})
            if "place" in tweak:
                # A label fixed by hand is the only candidate for its model, so the other labels are
                # placed around it, with the same rules between labels and lines.
                p = np.asarray(tweak["place"], dtype=float)
                if tweak.get("target") == "largest":
                    k = max(members, key=lambda k: sizes[k])
                else:
                    k = min(members, key=lambda k: np.linalg.norm(dots[k] - p))
                cands.append((i, p, k, visible_length(p, k, halves[i]), 0.0))
                continue
            found = []
            for p in places_for(halves[i]):
                best = None
                for k in members:
                    length = visible_length(p, k, halves[i])
                    others = np.delete(np.arange(len(dots)), k)
                    clear = (seg_gap(p, dots[k], dots[others]) - radii[others]).min()
                    if (
                        clear > _LINE_CLEARANCE
                        and length >= _MIN_LINE
                        and (best is None or length < best[1])
                    ):
                        best = (k, length)
                if best is not None:
                    pull = (np.linalg.norm(p - centre) - radius) ** 2
                    found.append((best[1] + _RING_PULL * pull, p, best[0], best[1]))
            found.sort(key=lambda c: c[0])
            kept = []
            for c in found:  # keep the best places, at least ``_THIN`` apart
                if all(np.linalg.norm(c[1] - q[1]) >= _THIN for q in kept):
                    kept.append(c)
                if len(kept) == _KEEP:
                    break
            cands += [(i, c[1], c[2], c[3], c[0]) for c in kept]
        if not cands:
            raise ValueError("no place for the labels")

        n = len(cands)
        conflicts = []
        for u in range(n):
            iu, pu, tu = cands[u][0], cands[u][1], cands[u][2]
            for v in range(u + 1, n):
                iv, pv, tv = cands[v][0], cands[v][1], cands[v][2]
                if iu == iv:
                    continue
                if (
                    angle_between(pu, pv) < _MIN_ANGLE
                    or boxes_overlap(pu, halves[iu], pv, halves[iv])
                    or seg_hits_box(pu, dots[tu], pv, halves[iv])
                    or seg_hits_box(pv, dots[tv], pu, halves[iu])
                    or segs_cross((pu, dots[tu]), (pv, dots[tv]))
                ):
                    conflicts.append((u, v))

        n_models = len(ring_models)
        rows = n_models + len(conflicts)
        a = lil_matrix((rows, n))
        for u, c in enumerate(cands):
            a[c[0], u] = 1
        for r, (u, v) in enumerate(conflicts, start=n_models):
            a[r, u] = a[r, v] = 1
        lower = np.concatenate([np.ones(n_models), np.full(len(conflicts), -np.inf)])
        upper = np.ones(rows)
        res = milp(
            c=np.array([c[4] for c in cands]),
            constraints=LinearConstraint(a.tocsr(), lower, upper),
            integrality=np.ones(n),
            bounds=(0, 1),
        )
        if not res.success:
            raise ValueError(
                f"the labels cannot be placed without clashes: {res.message}"
            )
        chosen = [cands[u] for u in np.flatnonzero(res.x > 0.5)]
        self.callout_length_mm = sum(c[3] for c in chosen) * axes_pt * 25.4 / 72
        for i, place, target, _, _ in chosen:
            tweak = adjust.get(ring_models[i], {})
            # A hand adjustment of this model's label, in axes fractions.
            if "place" in tweak:
                place = np.array(tweak["place"])
            elif "shift" in tweak:
                place = place + np.array(tweak["shift"])
            if tweak.get("target") == "nearest":
                members = [k for k, m in enumerate(models) if m == ring_models[i]]
                target = min(
                    members, key=lambda k: np.linalg.norm(dots[k] - np.asarray(place))
                )
            if tweak.get("target") == "largest":
                members = [k for k, m in enumerate(models) if m == ring_models[i]]
                target = max(members, key=lambda k: sizes[k])
            self._callout((texts[i], tuple(place)), models, sizes, xy, target)

    def _callout(self, callout, models, sizes, xy, target):
        """Write a label at a fixed place, with a thin line from inside it to the dot ``target``.

        A model with several endpoints has its tone as the box face, with white (or black, if the
        tone is too light) text. A model with one endpoint has a white face with no edge and black
        text. The line starts at the middle of the label, under the box, so it reaches the box's edge
        with no gap and ends inside it; it stops at the dot's edge.
        """
        text, text_xy = callout
        model = text.split(" ")[0]
        color = self._ring_color[model]
        single = color == ECOLI_MAP_RING_COLOR
        self.ax.annotate(
            text,
            xy=xy[target],
            xytext=text_xy,
            textcoords="axes fraction",
            fontsize=5,
            ha="center",
            va="center",
            color="black" if single else _text_color(color),
            bbox={
                "boxstyle": "round,pad=0.12",
                "fc": "white" if single else color,
                "ec": "none",
            },
            arrowprops={
                "arrowstyle": "-",
                "lw": 0.4,
                "color": "black",
                "patchA": None,  # start at the label's centre, not at its edge
                "shrinkA": 0,
                "shrinkB": np.sqrt(sizes[target]) / 2,  # points: stop at the dot's edge
            },
            zorder=5,
        )

    def _legends(self, models, consensus, named_on_map=()):
        """Two frameless legends in the corners the layout leaves empty: models (top left) and the
        dot-size key (bottom left). The cross on the ``eos5eya`` consensus dot has no legend entry.
        Models named on the map itself (``named_on_map``) are left out of the models legend.
        Symbols are drawn at the same scale as on the map."""
        ax = self.ax
        counts = {m: models.count(m) for m in dict.fromkeys(models)}  # every dot, consensus included
        order = sorted(
            (m for m in counts if m not in named_on_map),
            key=lambda m: (-counts[m], m),
        )
        model_handles = [
            Line2D(
                [],
                [],
                marker=self._marker[m],
                ls="",
                markersize=3 * _MARKER_SCALE.get(self._marker[m], 1.0),
                mfc="black",
                mec="none",
                label=f"{m} ({counts[m]})",
            )
            for m in order
        ]
        common = {
            "frameon": False,
            "borderaxespad": 0.0,  # 0.3 until 2026-12-07: up against the top, beside the colour bar
            "labelspacing": 0.25,
        }
        if not model_handles:  # every model may be named on the map instead
            return None
        legend = ax.legend(
            handles=model_handles,
            loc="upper left",
            handletextpad=0.3,
            handlelength=0.8,
            **common,
        )
        ax.add_artist(legend)
        # Centre line of the first entry, axes fraction: the colour-bar label is set on it.
        self.fig.canvas.draw()  # a legend is placed (loc) only when drawn
        renderer = self.fig.canvas.get_renderer()
        first = legend.get_texts()[0].get_window_extent(renderer)
        box = ax.get_window_extent(renderer)
        return ((first.y0 + first.y1) / 2 - box.y0) / box.height

    def _key_and_bar(self, norm, bounds, axes_pt, top_row_y=None):
        """The size key (bottom left) and the colour-bar legend (top right).

        ``top_row_y``, the centre line of the models legend's first entry (axes fraction), is where
        the colour-bar label goes, so the two read as one line; the bar keeps its distance below it.

        Bottom left: ``Train size``, the key circles and their decades, all centred on one
        horizontal line. Top right: ``Abx-like fraction`` with the label centred over the colour
        bar directly below it, and its tick labels below that. Symbols are drawn at the same scale
        as on the map.
        """
        ax = self.ax
        renderer = self.fig.canvas.get_renderer()
        axes_box = ax.get_window_extent(renderer)
        # The key and the bar are legends drawn as text, so it takes the stylia legend size like every
        # other legend (2026-12-05; was 5 pt).
        legend_fs = matplotlib.rcParams["legend.fontsize"]

        def put(x, y, text):
            t = ax.text(
                x, y, text, transform=ax.transAxes, fontsize=legend_fs, ha="left", va="center"
            )
            return t, t.get_window_extent(renderer).width / axes_box.width

        x = _ROW_X0
        # no colon (2026-12-06): at 6 pt it is the width the row was short of
        _, w = put(x, _KEY_Y, "Train size")
        x += w + _ROW_GAP
        for k in ECOLI_MAP_SIZE_KEY:
            diameter = np.sqrt(dot_area(k)) * ECOLI_MAP_DOT_SCALE  # points
            ax.plot(
                [x + diameter / axes_pt / 2],
                [_KEY_Y],
                marker="o",
                ms=diameter,
                mfc="white",
                mec=hue("silver"),
                mew=0.5,
                transform=ax.transAxes,
                clip_on=False,
            )
            x += diameter / axes_pt + _ROW_GAP / 2
            _, w = put(x, _KEY_Y, _decade_label(k))
            x += w + _ROW_GAP

        # The colour-bar legend is flush with the right edge, the label centred over the bar.
        bar_x1 = 1 - _BAR_RIGHT
        bar_x0 = bar_x1 - _BAR_W
        fill_y = _FILL_Y if top_row_y is None else top_row_y
        bar_y = fill_y - (_FILL_Y - _BAR_Y)
        label, _ = put(0.5, fill_y, _FILL_LABEL)
        label.set_ha("center")
        label.set_x((bar_x0 + bar_x1) / 2)
        cax = ax.inset_axes([bar_x0, bar_y - _BAR_H / 2, bar_x1 - bar_x0, _BAR_H])
        bar = self.fig.colorbar(
            ScalarMappable(norm=norm, cmap=self._cmap),
            cax=cax,
            orientation="horizontal",
        )
        bar.set_ticks([0.0, 0.5, 1.0])
        bar.ax.minorticks_off()  # a discrete bar would otherwise mark every bin edge
        bar.ax.tick_params(labelsize=legend_fs, length=1.5, width=0.4, pad=1)
        bar.outline.set_linewidth(0.4)
        self.cbar = bar
