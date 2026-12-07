"""The pathogen circles (Figure 2): models per priority pathogen, dot area = training-set size.

Drawn by ``scripts/04_pathogen_circles.py``. Moved here from ``src/plots_metadata.py`` on 2026-12-05,
when the panel left step 01 (Figure 1) for a step of its own in the Figure 2 block; the same day its
text went to 6 pt and its page a fixed 75 x 75 mm. On 2026-12-06 the size key became one row
(lower right) and the Source Type legend moved lower left.
"""

import math

import circlify
import matplotlib.patches as mpatches
from matplotlib import patheffects

from plotting_base import BasePlot
from plotting_colors import BAR_DEFAULT, SOURCE_TYPE_COLORS, hue
from plotting_utils import abbrev


# --------------------------------------------------------------------------------------
# Pathogen circle-treemap internals
# --------------------------------------------------------------------------------------
# Area encodes a model's training-set size as n ** AREA_EXPONENT. Raw sizes span 96 to 5,000,000
# compounds, so a linear encoding buries the small datasets, but the earlier 1 + ln(n) compression
# had a worse flaw: every model contributed at least ~5.5 to its group regardless of size, so a
# group's total tracked how MANY models it held rather than how much data — E. coli (12 models,
# 2.4M) outranked P. falciparum (7 models, 6.0M). A power transform makes a tiny model contribute
# tiny area, so model count stops inflating groups, and the exponent dials between data volume
# (1.0) and pure count (towards 0). At 0.5 the pathogen ordering follows data volume and the
# smallest Voronoi cell stays ~9x above the readable floor.
AREA_EXPONENT = 0.5
_PARENT_PAD = 0.5      # grey ring left around a pathogen's packed dots, in dot-radius units
_LABEL_PAD = 0.4       # gap between a circle rim and its label, in font heights
_LABEL_STEP = 0.7      # outward nudge once no angle around the circle is free, in font heights
# Angles tried around a circle, as offsets from the outward radial direction. Sliding the
# label around its own circle keeps it touching the circle it names; pushing it further out
# (the _LABEL_STEP fallback) is what breaks the association, so it is the last resort.
_LABEL_ANGLES = [0, 20, -20, 40, -40, 60, -60, 80, -80, 100, -100, 120, -120, 150, -150, 180]
# Round decade references for the dot-size legend, spanning the observed 96 - 5,000,000 range. Drawn
# as one row of circles, smallest on the left (2026-12-06; stacked before, nested before that).
_SIZE_LEGEND_KEYS = [100, 10_000, 1_000_000]
_SIZE_LEGEND_TITLE = "Training compounds"
# Every text in the panel (labels, size key, legend) is 6 pt (2026-12-05; labels were 5 pt).
_FONTSIZE = 6
# The saved page is exactly the declared footprint: the axes fill the figure and the save does not
# crop to content (2026-12-05; the tight crop left the page at whatever size the labels gave).
_GAP = 0.6             # gap between size-key slots, in font heights
_BOX_GAP = 0.3         # least space between two labels, in label heights
# The pathogen circles are placed so every one stays on the outside of the cluster (_exposed_pack).
_PACK_GAP = 1.0        # space between two pathogen circles, in data units
_PACK_ASPECT = 1.6     # weight on horizontal distance when choosing a spot: > 1 makes the cluster tall
_EXPOSED_FAN = (-40, -20, 0, 20, 40)   # outward directions (degrees) that must all stay open


def _size_datum(n):
    """Area-proportional datum for a training-set size (a mark's AREA ~ this value)."""
    return float(n) ** AREA_EXPONENT


def _nested_pack(groups):
    """Two-level circle packing with a single global dot scale.

    ``groups`` is ``[(key, [(item_id, datum), ...]), ...]``. Returns
    ``{key: (cx, cy, r_parent, [(x, y, r, item_id), ...])}`` where **every** dot radius is
    exactly ``sqrt(datum)`` regardless of which group it sits in, so dot areas are
    comparable across pathogens.

    Nesting via ``circlify``'s own hierarchy support would not give that: it rescales each
    parent's children to fill the parent, and the packing efficiency differs per group, so
    absolute child sizes drift between parents. Instead each group's dots are packed on their own
    (``circlify`` returns radii ``s * sqrt(datum)`` inside a unit enclosure, ``s`` constant
    per call), the group is scaled by ``1 / s`` to normalise the dots, and the parents are
    then placed by the radius each group needs with :func:`_exposed_pack`.
    """
    inner = {}
    for key, items in groups:
        cs = circlify.circlify([{"id": i, "datum": d} for i, d in items],
                               show_enclosure=False)
        s = cs[0].r / math.sqrt(cs[0].ex["datum"])
        unit = 1.0 / s                 # radius the packed dots occupy once normalised
        inner[key] = (unit, unit + _PARENT_PAD, cs)

    # Parents: placed one by one so that every pathogen circle stays on the outside of the cluster
    # (see _exposed_pack), which lets every name sit outside next to its circle.
    centres = _exposed_pack({k: v[1] for k, v in inner.items()})

    packed = {}
    for key, (cx, cy) in centres.items():
        unit, rho, cs = inner[key]
        turn = _small_dots_up([(c.x, c.y, c.r) for c in cs])
        cos_t, sin_t = math.cos(turn), math.sin(turn)
        dots = [(cx + (c.x * cos_t - c.y * sin_t) * unit, cy + (c.x * sin_t + c.y * cos_t) * unit,
                 c.r * unit, c.ex["id"]) for c in cs]
        packed[key] = (cx, cy, rho, dots)
    return packed


def _small_dots_up(dots):
    """Rotation (radians) that turns a packing's small dots to the top of its enclosure.

    ``dots`` is ``[(x, y, r)]`` around the enclosure centre. The plain centroid of the dots leans
    towards the many small ones, the area-weighted one towards the few big ones; the rotation turns
    the line from the second to the first straight up (user request 2026-12-06: E. coli's small
    dots sat along its bottom). The enclosure is a circle, so rotating its dots changes nothing
    outside it. Packings of one or two dots are left as circlify drew them.
    """
    if len(dots) < 3:
        return 0.0
    area = sum(r * r for _, _, r in dots)
    ax_, ay_ = (sum(x * r * r for x, _, r in dots) / area, sum(y * r * r for _, y, r in dots) / area)
    px, py = (sum(x for x, _, _ in dots) / len(dots), sum(y for _, y, _ in dots) / len(dots))
    if math.hypot(px - ax_, py - ay_) < 1e-9:
        return 0.0
    return math.pi / 2 - math.atan2(py - ay_, px - ax_)


def _pts_per_data(ax, fig):
    """Typographic points per data unit, read off the live ``transData``.

    Requires the figure to have been drawn at the current limits. Taken from the real
    transform rather than computed from ``get_position()`` and the limits: under
    ``aspect="equal"`` the drawn axes is not the nominal rect (here it comes out ~1.2x
    larger), so the analytic estimate silently mis-sizes both the label boxes and the
    size-legend markers.
    """
    (x0, _), (x1, _) = ax.transData.transform([(0, 0), (1, 0)])
    return (x1 - x0) * 72.0 / fig.dpi


def _text_extents(ax, fig, texts, fontsize):
    """Measure each string's rendered ``(width, height)`` in DATA units.

    Real extents from the renderer, not ``len(text) * some_aspect``: a character-count estimate
    is wrong per-string (glyph widths vary, and "S. pneumoniae" is far wider than its count
    suggests next to "E. coli"), and underestimating it is what let neighbouring genus labels
    touch even though the collision test reported them clear. Requires a prior draw.
    """
    renderer = fig.canvas.get_renderer()
    inv = ax.transData.inverted()
    out = {}
    for key, text in texts.items():
        artist = ax.text(0, 0, text, fontsize=fontsize)
        bb = artist.get_window_extent(renderer=renderer)
        artist.remove()
        (x0, y0), (x1, y1) = inv.transform([(bb.x0, bb.y0), (bb.x1, bb.y1)])
        out[key] = (abs(x1 - x0), abs(y1 - y0))
    return out


def _text_box(x, y, w, h, ha, va):
    """Bounding box of a text of size ``(w, h)`` anchored at ``(x, y)`` with ``ha``/``va``."""
    x0 = x if ha == "left" else x - w if ha == "right" else x - w / 2
    y0 = y if va == "bottom" else y - h if va == "top" else y - h / 2
    return (x0, y0, x0 + w, y0 + h)


def _boxes_overlap(a, b):
    """Whether two boxes overlap or come closer than ``_BOX_GAP`` of the shorter one's height.

    Touching counts as overlapping: at 6 pt, "A. baumannii" and "K. pneumoniae" placed edge to edge
    read as one label.
    """
    g = _BOX_GAP * min(a[3] - a[1], b[3] - b[1])
    return not (a[2] + g <= b[0] or b[2] + g <= a[0] or a[3] + g <= b[1] or b[3] + g <= a[1])


def _box_hits_circle(box, cx, cy, r):
    nx = min(max(cx, box[0]), box[2])       # box point closest to the circle centre
    ny = min(max(cy, box[1]), box[3])
    return (nx - cx) ** 2 + (ny - cy) ** 2 < r * r


def _align_for_angle(deg):
    """Alignment for a label anchored in direction ``deg``, so text grows away from the circle."""
    deg = ((deg + 180) % 360) - 180
    if -45 <= deg < 45:
        return "left", "center"
    if 45 <= deg < 135:
        return "center", "bottom"
    if deg >= 135 or deg < -135:
        return "right", "center"
    return "center", "top"


def _blocks(c, other, origin, turn=0.0):
    """Whether ``other`` lies across ``c``'s outward direction from ``origin``, turned by ``turn``."""
    (cx, cy, r), (ox, oy, orr), (gx, gy) = c, other, origin
    a = math.atan2(cy - gy, cx - gx) + math.radians(turn)
    ux, uy = math.cos(a), math.sin(a)
    t = (ox - cx) * ux + (oy - cy) * uy
    return t > 0 and abs((ox - cx) * uy - (oy - cy) * ux) < orr + 0.5 * r


def _exposed_pack(radii):
    """Centres for pathogen circles of the given radii, every one on the outside of the cluster.

    ``radii`` is ``{key: radius}``. Circles are placed largest first, each touching one already in
    place, at the spot nearest the cluster's centre (area-weighted) where (a) it overlaps nothing,
    (b) the view outwards from the centre is open over the fan ``_EXPOSED_FAN``, and (c) it does not
    close the outward view of any circle already placed. So no circle ends up buried, and every
    name can sit outside next to its circle with a short line (user request 2026-12-05; circlify's
    packing buried Campylobacter, Enterobacter, H. pylori and M. tuberculosis inside).
    """
    order = sorted(radii, key=lambda k: -radii[k])
    first = order[0]
    placed = {first: (0.0, 0.0, radii[first])}
    if len(order) > 1:
        k2 = order[1]
        # The second circle goes below the first, so the cluster starts out tall, not wide.
        placed[k2] = (0.0, -(radii[first] + radii[k2] + _PACK_GAP), radii[k2])
    for key in order[2:]:
        r = radii[key]
        area = sum(c[2] ** 2 for c in placed.values())
        g = (sum(c[0] * c[2] ** 2 for c in placed.values()) / area,
             sum(c[1] * c[2] ** 2 for c in placed.values()) / area)
        best = None
        for ox, oy, orr in placed.values():
            for deg in range(0, 360, 2):
                a = math.radians(deg)
                nx = ox + (orr + r + _PACK_GAP) * math.cos(a)
                ny = oy + (orr + r + _PACK_GAP) * math.sin(a)
                if any(math.hypot(nx - px, ny - py) < pr + r + _PACK_GAP - 1e-6
                       for px, py, pr in placed.values()):
                    continue
                new = (nx, ny, r)
                if any(_blocks(new, c, g, turn) for c in placed.values() for turn in _EXPOSED_FAN):
                    continue
                # Keep earlier circles open too, except the ones at the very centre of the cluster.
                if any(_blocks(c, new, g) for c in placed.values()
                       if math.hypot(c[0] - g[0], c[1] - g[1]) > c[2]):
                    continue
                # Horizontal distance counts _PACK_ASPECT times more, so the cluster grows
                # upwards and downwards rather than sideways (taller than wide).
                d = math.hypot((nx - g[0]) * _PACK_ASPECT, ny - g[1])
                if best is None or d < best[0]:
                    best = (d, nx, ny)
        if best is None:                     # nothing satisfies every rule: nearest free spot
            raise ValueError(f"_exposed_pack: no open spot for {key}")
        placed[key] = (best[1], best[2], r)
    return {k: (v[0], v[1]) for k, v in placed.items()}


def _segment_hits_circle(p, q, cx, cy, r):
    """Whether the segment ``p``-``q`` passes through the circle ``(cx, cy, r)``."""
    (px, py), (qx, qy) = p, q
    dx, dy = qx - px, qy - py
    L2 = dx * dx + dy * dy
    t = 0.0 if L2 == 0 else max(0.0, min(1.0, ((cx - px) * dx + (cy - py) * dy) / L2))
    return math.hypot(px + t * dx - cx, py + t * dy - cy) < r


def _place_labels(circles, labels, extents, line_height, xlim, ylim, extra_blocks=()):
    """Label placement for ``circles`` = ``[(cx, cy, r, key)]``: every name outside, with a line.

    Every name sits outside its circle and is joined to its rim by a line (2026-12-05: no names
    inside circles, and always a line, even for a name right next to its circle, so ownership is
    never in doubt). Candidate spots run around the circle through ``_LABEL_ANGLES`` and outwards in
    ``_LABEL_STEP`` steps. Each is scored, best first, by:

    1. tier — 0: clear of every placed label and every circle, and its line crosses no other circle;
       1: as 0 but the line crosses a circle; 2: clear of labels only;
    2. distance out (step);
    3. turn away from the preferred direction: straight up for circles in the upper half, so their
       names stack above the packing, and straight outwards for the rest.

    Largest circles go first. ``extra_blocks`` (the size key and the legend) count as placed labels.
    Returns ``([(x, y, ha, va, text, "leader", (cx, cy, r))], [box])``.
    """
    lh = line_height
    placed = list(extra_blocks)
    cluster_left = min(c[0] - c[2] for c in circles)
    out = []
    for cx, cy, r, key in sorted(circles, key=lambda c: -c[2]):
        text = labels[key]
        w, h = extents[key]
        outward = math.degrees(math.atan2(cy, cx)) if math.hypot(cx, cy) > 1e-9 else -90.0
        prefer = 90.0 if cy > 0 else outward
        # Circles on the left take their name above or below, never to the side, so the names do
        # not stick out past the left edge of the cluster (user request 2026-12-06).
        vertical_only = cx < -r
        if vertical_only and cy <= 0:
            prefer = -90.0
        others = [c for c in circles if c[3] != key]
        best = None
        for step in range(40):
            off = (_LABEL_PAD + step * _LABEL_STEP) * lh
            for delta in _LABEL_ANGLES:
                deg = prefer + delta
                a = math.radians(deg)
                if vertical_only:
                    # Centred above or below the anchor, even on a diagonal, so the name reaches
                    # no further left than half its width past the anchor.
                    if abs(delta) > 80:
                        continue
                    ha, va = "center", ("bottom" if math.sin(a) > 0 else "top")
                else:
                    ha, va = _align_for_angle(deg)
                x, y = cx + math.cos(a) * (r + off), cy + math.sin(a) * (r + off)
                box = _text_box(x, y, w, h, ha, va)
                # How far (in line heights) the name reaches past the cluster's left edge.
                overshoot = math.ceil(max(0.0, cluster_left - box[0]) / lh) if vertical_only else 0
                if any(_boxes_overlap(box, b) for b in placed):
                    continue
                if any(_box_hits_circle(box, *c[:3]) for c in circles):
                    tier = 2
                else:
                    rim = (cx + math.cos(a) * r, cy + math.sin(a) * r)
                    tier = 1 if any(_segment_hits_circle((x, y), rim, *c[:3]) for c in others) else 0
                score = (tier, step + overshoot, abs(delta))
                if best is None or score < best[0]:
                    best = (score, x, y, ha, va, box)
            if best is not None and best[0][0] == 0:
                break                               # nearest fully clear spot found
        _, x, y, ha, va, box = best
        placed.append(box)
        out.append((x, y, ha, va, text, "leader", (cx, cy, r)))
    return out, placed[len(extra_blocks):]


def _size_key_layout(h, label_ws):
    """Size key, as ``(width, height, [(key, r, cx, cy)], value_y, title_y)`` in data units.

    One row of circles, smallest on the left, standing on one baseline, the values on one line
    below, each centred under its circle, and the title on top (user request 2026-12-06; the
    circles were stacked). Positions are
    from the key's lower-left corner. ``h`` is the font height and ``label_ws`` maps each key to its
    value's width, both in data units.
    """
    radii = sorted(((k, math.sqrt(_size_datum(k))) for k in _SIZE_LEGEND_KEYS), key=lambda t: t[1])
    rmax = max(r for _, r in radii)
    gap = _GAP * h
    # Each circle's slot is as wide as the circle or its value, whichever is wider.
    half = [max(r, label_ws[k] / 2) for k, r in radii]
    value_y = h                                   # top of the values (they hang from here)
    base = value_y + 0.4 * h                      # the circles stand on this line
    cols, x = [], half[0]
    for i, (k, r) in enumerate(radii):
        if i:
            x += half[i - 1] + gap + half[i]
        cols.append((k, r, x, base + r))
    title_y = base + 2 * rmax + 0.4 * h
    return x + half[-1], title_y + h, cols, value_y, title_y


class PathogenTreemapPlot(BasePlot):
    """Circle-treemap of models per priority pathogen.

    One circle per pathogen, placed so every one is on the outside of the cluster
    (:func:`_exposed_pack`), holding one dot per model (packed with ``circlify``). Dot **area**
    encodes that model's training-set size as ``n ** AREA_EXPONENT`` (see ``_size_datum``) on a single
    global scale, so a dot means the same thing in every circle; a pathogen's circle is only an
    ENCLOSURE, sized to whatever radius the packing needs plus a constant ring — its area encodes
    nothing, and because a packed enclosure grows with the number of dots inside it, it tracks
    model count no matter what the dots encode. Dot colour encodes Source Type. Genus labels sit outside their circle, pushed radially outward
    until they clear every other label and circle.

    Which models appear is driven by ``training_sizes_path``, not by the Airtable Target
    Organism field: that config file is the curated model-to-pathogen mapping (rows whose
    organism assignment was too generic to be meaningful were removed by hand), so it shows fewer
    models than Target Organism counts.

    A Figure 2 panel, drawn by step 04 (until 2026-12-05 it was drawn by step 01).

    Parameters
    ----------
    df                  : the (Status == "Ready") metadata DataFrame — supplies Source Type.
    pathogens_path      : CSV with ``pathogen`` / ``code`` columns (priority pathogens); sets
                          the display label and which codes are eligible.
    training_sizes_path : CSV with ``eosid`` / ``pathogen`` (code) / ``training_size`` — one
                          row per dot.
    cells               : footprint on the reference grid as ``(rows, cols)``.
    """

    def __init__(self, ax=None, df=None, pathogens_path=None, training_sizes_path=None,
                 cells=(3, 3)):
        BasePlot.__init__(self, ax=ax, cells=cells)
        self.name = "pathogen_circles"
        import pandas as pd

        # The axes fill the whole figure, so the saved page is exactly the footprint (see save).
        # stylia's tight-layout engine is switched off first, or it would move the axes again.
        self.fig.set_layout_engine("none")
        self.ax.set_position([0, 0, 1, 1])
        # Measure text at the save resolution. At the default 100 dpi, hinted glyphs come out
        # narrower than at 600 dpi, so labels measured clear touched in the saved file.
        self.fig.set_dpi(600)
        ax = self.ax
        pathogens = pd.read_csv(pathogens_path)
        sizes = pd.read_csv(training_sizes_path)

        source_type = dict(zip(df["Identifier"], df["Source Type"].fillna("External")))
        display = {r["code"]: abbrev(r["pathogen"]) for _, r in pathogens.iterrows()}

        # One group per pathogen, one item per model row. Ordered by model count so the
        # layout is stable across runs.
        groups = []
        for code in pathogens["code"]:
            g = sizes[sizes["pathogen"] == code]
            if g.empty:
                continue
            groups.append((code, [(r["eosid"], _size_datum(r["training_size"]))
                                  for _, r in g.iterrows()]))
        groups.sort(key=lambda kv: -len(kv[1]))

        packed = _nested_pack(groups)
        circles = [(cx, cy, rho, code) for code, (cx, cy, rho, _) in packed.items()]

        for code, (cx, cy, rho, dots) in packed.items():
            ax.add_patch(mpatches.Circle((cx, cy), rho, facecolor=hue("silver", lighten=0.15),
                                         edgecolor="white", zorder=1))
            for dx, dy, dr, eosid in dots:
                color = SOURCE_TYPE_COLORS.get(source_type.get(eosid), BAR_DEFAULT)
                ax.add_patch(mpatches.Circle((dx, dy), dr, facecolor=color,
                                             edgecolor="white", linewidth=0.3, zorder=3))

        # Labels sit outside the circles, so the axis extent depends on where they land while
        # their size in data units depends on the extent. Iterate: apply the limits, draw to
        # read the true data-to-points scale, place, refit. Three passes is ample — the extent
        # stops growing once the labels stop getting wider.
        x0 = min(c[0] - c[2] for c in circles)
        x1 = max(c[0] + c[2] for c in circles)
        y0 = min(c[1] - c[2] for c in circles)
        y1 = max(c[1] + c[2] for c in circles)
        slack = 0.10 * max(x1 - x0, y1 - y0)
        xlim, ylim = (x0 - slack, x1 + slack), (y0 - slack, y1 + slack)
        # Centred anchor on purpose: the packing is square, so anchor="N" would leave no
        # room under it and the size legend would land on the bottom circles. Centring
        # splits the slack, putting half of it just below the packing.
        ax.set_aspect("equal")
        ax.set_axis_off()

        # The Source Type legend (lower left) and the size key (lower right) sit in the bottom
        # corners, inside the horizontal reach of the bubbles and names: neither sticks out further
        # than the outermost name (user request 2026-12-06; they had swapped sides and sat at the
        # page edges). The packing may drop between them; the bottom limit is set so neither corner
        # block overlaps a bubble or a label. Both blocks are also obstacles for label placement.
        key_values = {k: f"{k:,}" for k in _SIZE_LEGEND_KEYS}
        # No border padding, so the legend's measured box is where its swatches start.
        leg = self.legend(SOURCE_TYPE_COLORS, loc="lower left", borderpad=0, borderaxespad=0)
        ax.add_artist(leg)

        def measure():
            """Font height, widest key value and the legend's (w, h), all in data units."""
            self.fig.canvas.draw()
            per_data = _pts_per_data(ax, self.fig)
            px_to_data = 72.0 / self.fig.dpi / per_data
            lb = leg.get_window_extent(self.fig.canvas.get_renderer())
            label_w = {k: w for k, (w, _) in
                       _text_extents(ax, self.fig, key_values, _FONTSIZE).items()}
            return (_FONTSIZE / per_data, label_w,
                    (lb.width * px_to_data, lb.height * px_to_data))

        def corner_boxes(reach, ylim, h, label_w, leg_wh):
            """Footprints of the size key (lower right) and the legend (lower left), in data units.

            ``reach`` is the horizontal extent ``(left, right)`` of the bubbles and names; the
            blocks are flush with it, so they never stick out past the names.
            """
            kw, kh, _, _, _ = _size_key_layout(h, label_w)
            pad = 0.5 * h
            key = (reach[1] - kw, ylim[0] + pad, reach[1], ylim[0] + pad + kh)
            lw, lh = leg_wh
            legend = (reach[0], ylim[0] + pad, reach[0] + lw, ylim[0] + pad + lh)
            return [key, legend]

        def lowest_bottom(x_lo, x_hi, boxes):
            """Lowest point of any bubble or label box overlapping the x range [x_lo, x_hi]."""
            ys = [cy - r for cx, cy, r, _ in circles if cx + r > x_lo and cx - r < x_hi]
            ys += [b[1] for b in boxes if b[2] > x_lo and b[0] < x_hi]
            return min(ys) if ys else None

        reach = (x0, x1)
        for _ in range(6):
            ax.set_xlim(*xlim)
            ax.set_ylim(*ylim)
            h, label_w, leg_wh = measure()
            extents = _text_extents(ax, self.fig, display, _FONTSIZE)
            _texts, boxes = _place_labels(circles, display, extents, h, xlim, ylim,
                                          corner_boxes(reach, ylim, h, label_w, leg_wh))
            bx0 = min([x0] + [b[0] for b in boxes])
            bx1 = max([x1] + [b[2] for b in boxes])
            reach = (bx0, bx1)
            by0 = min([y0] + [b[1] for b in boxes])
            by1 = max([y1] + [b[3] for b in boxes])
            margin = 0.02 * max(bx1 - bx0, by1 - by0)
            xlim = (bx0 - margin, bx1 + margin)
            bottom = by0 - margin
            # Lower the bottom until each corner block clears whatever lies above it.
            for blk in corner_boxes(reach, (0.0, 1.0), h, label_w, leg_wh):
                above = lowest_bottom(blk[0], blk[2], boxes)
                if above is not None:
                    bottom = min(bottom, above - 0.5 * h - blk[3])
            ylim = (bottom, by1 + margin)
            # Square limits for the square page, the shorter side widened evenly on both ends.
            dw, dh = xlim[1] - xlim[0], ylim[1] - ylim[0]
            if dw > dh:
                ylim = (ylim[0] - (dw - dh) / 2, ylim[1] + (dw - dh) / 2)
            else:
                xlim = (xlim[0] - (dh - dw) / 2, xlim[1] + (dh - dw) / 2)

        # Final placement AT the converged limits, keeping them. The loop above refits the
        # limits after each placement, so its last result was decided against stale limits.
        ax.set_xlim(*xlim)
        ax.set_ylim(*ylim)
        h, label_w, leg_wh = measure()
        extents = _text_extents(ax, self.fig, display, _FONTSIZE)
        kbox, lbox = corner_boxes(reach, ylim, h, label_w, leg_wh)
        texts, boxes = _place_labels(circles, display, extents, h, xlim, ylim, [kbox, lbox])
        final_reach = (min([x0] + [b[0] for b in boxes]), max([x1] + [b[2] for b in boxes]))
        if abs(final_reach[0] - reach[0]) > 0.05 * h or abs(final_reach[1] - reach[1]) > 0.05 * h:
            raise ValueError("pathogen_circles: the names moved in the final placement, so the "
                             "corner blocks no longer line up with them")
        leg.set_bbox_to_anchor((lbox[0], lbox[1]), transform=ax.transData)

        # Kept for inspection: overlapping genus labels are the recurring failure mode here.
        self.labels = texts
        # A white stroke keeps every label legible where it crosses a dot or a neighbouring
        # disc, without punching an opaque hole in the shapes underneath.
        for x, y, ha, va, text, mode, (ccx, ccy, cr) in texts:
            if mode == "leader":
                # Thin line from the label back to its circle's rim, so a label parked in
                # distant free space still reads as belonging to that circle.
                dx, dy = ccx - x, ccy - y
                d = math.hypot(dx, dy)
                if d > cr:
                    ax.plot([x, ccx - dx / d * cr], [y, ccy - dy / d * cr],
                            color=hue("silver"), linewidth=0.5, zorder=3)
            ax.text(x, y, text, ha=ha, va=va, fontsize=_FONTSIZE, zorder=4,
                    path_effects=[patheffects.withStroke(linewidth=1.2, foreground="white")])

        # Size = training-set size: one row of circles in the lower-right corner, smallest on the
        # left, each value centred below. Drawn in DATA coordinates, so they are exactly to scale
        # with the dots by construction.
        _, _, cols, value_y, title_y = _size_key_layout(h, label_w)
        kx0, ky0 = kbox[0], kbox[1]
        for key, r, cx, cy in cols:
            ax.add_patch(mpatches.Circle((kx0 + cx, ky0 + cy), r, facecolor="none",
                                         edgecolor=hue("silver"), linewidth=0.7, zorder=3))
            ax.text(kx0 + cx, ky0 + value_y, key_values[key], ha="center", va="top",
                    fontsize=_FONTSIZE, zorder=4)
        ax.text(kx0, ky0 + title_y, _SIZE_LEGEND_TITLE, ha="left", va="bottom",
                fontsize=_FONTSIZE, zorder=4)
        self._check_inside()

        self.label(title="Models targeting priority pathogens")

    def _check_inside(self):
        """Raise if any text would fall outside the fixed page."""
        self.fig.canvas.draw()
        r = self.fig.canvas.get_renderer()
        page = self.fig.bbox
        for t in self.ax.texts + (self.ax.get_legend().get_texts() if self.ax.get_legend() else []):
            bb = t.get_window_extent(r)
            if bb.x0 < page.x0 - 0.5 or bb.y0 < page.y0 - 0.5 or bb.x1 > page.x1 + 0.5 or bb.y1 > page.y1 + 0.5:
                raise ValueError(f"pathogen_circles: '{t.get_text()}' falls outside the page")

    def save(self, output_dir, pdf=True):
        """Save the whole figure, uncropped, so the page is exactly the declared footprint."""
        import os

        import matplotlib.pyplot as plt

        for sub, ext in (("png", ".png"), ("pdf", ".pdf")):
            if sub == "pdf" and not pdf:
                continue
            os.makedirs(os.path.join(output_dir, sub), exist_ok=True)
            self.fig.savefig(os.path.join(output_dir, sub, self.name + ext), dpi=600)
        plt.close(self.fig)
