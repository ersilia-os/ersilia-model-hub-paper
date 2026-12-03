"""Endpoints atlas, geography — turn the cell-based territory layout into a map with winding borders.

The step-17 territory layout assigns every endpoint to one square cell, so countries and provinces
are unions of squares. A map should not look like that. This module rebuilds the territories on a
fine raster: every country (and, inside it, every province) is a smoothed version of its cells, a
little seeded multi-scale noise is added so borders wind like real ones, and the territory of each
fine pixel is the highest-scoring one. Borders are then traced as polylines, one set per pair of
neighbouring territories, so each shared border is drawn exactly once.

Everything is deterministic given ``seed`` (``RANDOM_SEED`` in ``src/default.py``). Cell units are
used throughout: the sheet spans ``[0, cols]`` in x (columns) and ``[0, rows]`` in y (rows, pointing
down). The grid may be rectangular: pass ``(rows, cols)`` as ``grid``.

Depends only on numpy / scipy / contourpy (a matplotlib dependency).
"""

import contourpy
import numpy as np
from scipy.ndimage import (
    distance_transform_edt,
    gaussian_filter,
    label,
)

#: Distance (cells) from a country border to the centre of its category stripe, on each side.
STRIPE_OFFSET = 0.085

#: Display names for long country names (spaced capitals on the map).
SHORT_NAMES = {
    "Bacterial permeability and accumulation": "Permeability",
    "Drug-likeness and synthesis": "Drug-likeness",
    "Ersilia reference library": "Reference library",
    "Medicinal chemistry (ChEMBL)": "ChEMBL",
}


def _noise(rng, shape, sigma_px):
    """Unit-variance smooth noise field."""
    field = gaussian_filter(rng.standard_normal(shape), sigma_px, mode="wrap")
    return field / field.std()


def _fill_nearest(labels, invalid):
    """Replace ``invalid`` pixels of ``labels`` by the label of the nearest valid pixel."""
    idx = distance_transform_edt(invalid, return_distances=False, return_indices=True)
    return labels[tuple(idx)]


def _drop_islands(labels, min_px, domain=None, keep_largest_only=False):
    """Merge connected pieces smaller than ``min_px`` pixels into their nearest neighbour label.

    ``domain`` (boolean) restricts the work to part of the raster; pixels outside it are untouched.
    With ``keep_largest_only`` every piece but the largest one of each label is merged, whatever its
    size (used for countries, which must be a single region).
    """
    out = labels.copy()
    dom = np.ones(labels.shape, bool) if domain is None else domain
    small = np.zeros(labels.shape, bool)
    for lab in np.unique(labels[dom]):
        comp, n = label((labels == lab) & dom)
        if n <= 1:
            continue
        sizes = np.bincount(comp.ravel())
        keep = np.argmax(sizes[1:]) + 1  # always keep the biggest piece of a label
        for i in range(1, n + 1):
            if i != keep and (keep_largest_only or sizes[i] < min_px):
                small |= comp == i
    if small.any():
        valid = dom & ~small
        out = np.where(dom, _fill_nearest(labels, ~valid), labels)
    return out


def build_geography(
    layout,
    grid,
    weights=None,
    lattices=None,
    res=64,
    seed=42,
    smooth=0.55,
    amp=(0.22, 0.07),
    corr=(0.9, 0.3),
    min_island=0.8,
):
    """Winding territories, borders and names for a territory layout.

    Parameters
    ----------
    layout : pandas.DataFrame
        ``tile``, ``country``, ``province`` (empty string = none), ``row``, ``col`` of every grid cell
        (several cells can belong to one tile).
    weights : dict or None
        Weight per tile id, which sets the tile's area inside its province (default 1 for every tile).
    lattices : dict or None
        ``{(country, province): [tile ids]}`` for provinces drawn as a regular lattice of equal cells (the
        Chemical space provinces): the ids are row-major on a square lattice, and replace the layout's own tiles
        of that province.
    grid : int or tuple of int
        Grid side in cells, or ``(rows, cols)`` for a rectangular sheet.
    res : int
        Fine-raster pixels per cell.
    seed : int
        Random seed for the border noise.
    smooth : float
        Gaussian smoothing of each territory's cell mask, in cells.
    amp, corr : tuple of float
        Amplitude (relative to the unit territory score) and correlation length (cells) of each
        noise octave; two octaves: broad bends, then fine wiggle.
    min_island : float
        Pieces smaller than this many square cells are merged into their neighbour.

    Returns
    -------
    dict
        ``countries`` / ``provinces`` (names, provinces as ``(country, province)``), ``label_country``
        and ``label_province`` (fine rasters of indices, shape ``(rows*res, cols*res)``), ``empty``
        (boolean rows x cols, cells holding no endpoint), ``borders`` (list of dicts with ``kind``,
        ``a``, ``b`` and ``paths`` in cell units), ``names`` (list of dicts with ``text``, ``x``,
        ``y``, ``angle``, ``length``, ``kind``) and ``res``.
    """
    rows = layout["row"].to_numpy()
    cols = layout["col"].to_numpy()
    countries = layout["country"].to_numpy()
    provinces = layout["province"].fillna("").to_numpy()
    nr, nc = (grid, grid) if np.isscalar(grid) else tuple(grid)
    size = (nr * res, nc * res)
    rng = np.random.default_rng(seed)

    keys = sorted(set(zip(countries, provinces)))
    cnames = sorted(set(countries))

    # Sea first: territories are shaped on land only, so a large empty sea does not claim land pieces.
    empty = np.ones((nr, nc), bool)
    empty[rows, cols] = False
    sea, sea_rings = build_sea(empty, res, seed=seed)
    land = ~sea

    def score_field(sel):
        ind = np.zeros((nr, nc))
        ind[rows[sel], cols[sel]] = 1.0
        return gaussian_filter(
            np.kron(ind, np.ones((res, res))), smooth * res, mode="nearest"
        )

    def wiggle():
        return sum(a * _noise(rng, size, c * res) for a, c in zip(amp, corr))

    pfield = {k: score_field((countries == k[0]) & (provinces == k[1])) for k in keys}
    cfield = {c: sum(pfield[k] for k in keys if k[0] == c) for c in cnames}
    label_country = np.argmax(np.stack([cfield[c] + wiggle() for c in cnames]), axis=0)
    label_country = _drop_islands(
        label_country, min_island * res * res, domain=land, keep_largest_only=True
    )

    label_province = np.full(size, -1, dtype=int)
    for ci, c in enumerate(cnames):
        ks = [k for k in keys if k[0] == c]
        dom = label_country == ci
        stack = np.stack([pfield[k] + wiggle() for k in ks])
        local = np.argmax(stack, axis=0)
        glob = np.array([keys.index(k) for k in ks])[local]
        label_province = np.where(dom, glob, label_province)
        if len(ks) > 1:
            label_province = _drop_islands(
                label_province, min_island * res * res / 2, domain=dom & land
            )

    borders = []
    for kind, lab, allowed in (
        ("country", label_country, None),
        ("province", label_province, lambda a, b: keys[a][0] == keys[b][0]),
    ):
        # Borders are only traced where both sides are land: territories that meet through the sea
        # (the gap beside the continent) have no border.
        lab_land = np.where(land, lab, -1)
        for a, b in _adjacent_pairs(lab_land):
            if allowed is not None and not allowed(a, b):
                continue
            paths = _clip_to_land(_border_paths(lab_land, a, b, res), sea, res)
            if paths:
                border = {"kind": kind, "a": int(a), "b": int(b), "paths": paths}
                if kind == "country":
                    border["stripe_a"], border["stripe_b"] = _stripe_paths(
                        paths, lab, a, b, res
                    )
                borders.append(border)

    names = _place_names(label_country, label_province, cnames, keys, res, ~sea)
    weights = {t: 1.0 for t in set(layout["tile"])} if weights is None else weights
    tiles = build_tiles(
        layout, keys, label_province, sea, res, weights, seed=seed, lattices=lattices
    )
    return {
        "countries": cnames,
        "provinces": keys,
        "label_country": label_country,
        "label_province": label_province,
        "empty": empty,
        "borders": borders,
        "names": names,
        "res": res,
        "shape": (nr, nc),
        "sea": sea_rings,
        "sea_mask": sea,
        "tiles": tiles,
        "label_tile": tiles["label"],
        "tile_names": tiles["names"],
    }


def _adjacent_pairs(lab):
    """Unordered pairs of different, non-negative labels that touch (4-neighbourhood)."""
    pairs = set()
    for a, b in ((lab[:, :-1], lab[:, 1:]), (lab[:-1, :], lab[1:, :])):
        diff = a != b
        for x, y in set(zip(a[diff].tolist(), b[diff].tolist())):
            if x >= 0 and y >= 0:
                pairs.add((min(x, y), max(x, y)))
    return sorted(pairs)


def _border_paths(lab, a, b, res, min_len=0.35):
    """Polylines (cell units) of the border between labels ``a`` and ``b`` only."""
    z = np.ma.masked_array((lab == a).astype(float), mask=~((lab == a) | (lab == b)))
    paths = []
    for line in contourpy.contour_generator(z=z).lines(0.5):
        xy = (np.asarray(line) + 0.5) / res
        if len(xy) < 6:
            continue
        length = np.sum(np.hypot(*np.diff(xy, axis=0).T))
        if length >= min_len:
            paths.append(xy.round(3).tolist())
    return paths


def _clip_to_land(paths, sea, res, min_pts=6, min_len=0.3):
    """Keep the parts of border polylines that run over land; cut away the parts in the sea.

    A border between two territories that meet only through the sea (for instance the gap beside the
    continent) would otherwise leave coloured slivers on the coast.
    """
    ny, nx = sea.shape
    out = []

    def keep_run(run):
        if len(run) < min_pts:
            return
        xy_ = np.asarray(run)
        # Tiny leftovers along a coast are slivers, not borders.
        if np.sum(np.hypot(*np.diff(xy_, axis=0).T)) >= min_len:
            out.append(run)

    for path in paths:
        xy = np.asarray(path)
        ix = np.clip((xy[:, 0] * res).astype(int), 0, nx - 1)
        iy = np.clip((xy[:, 1] * res).astype(int), 0, ny - 1)
        keep = ~sea[iy, ix]
        run = []
        for pt, k in zip(xy.tolist(), keep):
            if k:
                run.append(pt)
                continue
            keep_run(run)
            run = []
        keep_run(run)
    return out


def build_sea(empty, res, seed=42, blur=0.3, amp=0.1, corr=0.6):
    """Irregular "sea" for the cells that hold no endpoint, as a boolean fine raster plus outlines.

    The square empty cells are blurred and nudged by smooth noise, so they read as a coast, not as
    missing squares. Returned outlines are closed rings in cell units (padded past the sheet edge
    so a coast that meets the edge is closed outside the frame).

    Returns
    -------
    tuple
        ``(mask, rings)``: ``mask`` is ``(rows*res, cols*res)`` bool, ``rings`` a list of vertex lists.
    """
    sy, sx = empty.shape[0] * res, empty.shape[1] * res
    rng = np.random.default_rng(seed + 7)
    field = gaussian_filter(
        np.kron(empty.astype(float), np.ones((res, res))), blur * res, mode="nearest"
    )
    field = field + amp * _noise(rng, (sy, sx), corr * res)
    mask = field > 0.5
    pad = 3
    padded = np.pad(field, pad, mode="edge")
    gen = contourpy.contour_generator(
        (np.arange(sx + 2 * pad) - pad + 0.5) / res,
        (np.arange(sy + 2 * pad) - pad + 0.5) / res,
        padded,
        name="serial",
        fill_type=contourpy.FillType.OuterCode,
    )
    polys, _ = gen.filled(0.5, np.inf)
    rings = [np.asarray(p).round(3).tolist() for p in polys]
    return mask, rings


def _power_diagram(pts, seeds, share, area, iters=60, lloyd=20, damp=0.8):
    """Area-weighted Voronoi (power) diagram of ``pts`` around ``seeds``.

    Each point goes to the seed with the smallest ``|p - c|^2 - w``. The additive weights ``w`` are
    adjusted until the share of points held by each seed matches ``share``; for the first ``lloyd``
    iterations the seeds also drift towards the centroid of their points (Lloyd relaxation), which makes
    the regions even and organic.

    Parameters
    ----------
    pts : numpy.ndarray
        (n, 2) point coordinates (cell units), a regular sample of the region to divide.
    seeds : numpy.ndarray
        (m, 2) starting seed positions.
    share : numpy.ndarray
        (m,) wanted share of the region for each seed (sums to 1).
    area : float
        Area of the region in square cells (sets the size of the weight steps).
    iters, lloyd : int
        Number of iterations in all, and of those with Lloyd relaxation.
    damp : float
        Step size of the weight update (1 = a full step).

    Returns
    -------
    tuple of numpy.ndarray
        Final ``(seeds, weights)``.
    """
    m = len(seeds)
    c = seeds.astype(float).copy()
    w = np.zeros(m)
    n = len(pts)
    tgt = share * n
    for it in range(iters):
        d2 = ((pts[:, None, :] - c[None, :, :]) ** 2).sum(-1) - w[None, :]
        lab = d2.argmin(1)
        cnt = np.bincount(lab, minlength=m).astype(float)
        if it < lloyd:
            for j in range(m):
                if cnt[j]:
                    c[j] = 0.7 * c[j] + 0.3 * pts[lab == j].mean(0)
        w += damp * 0.5 * (tgt - cnt) / n * area
        if it >= lloyd and np.abs(cnt - tgt).max() <= 0.02 * n * share.max():
            break
    return c, w


def build_tiles(
    layout, keys, label_province, sea, res, weights, seed=42, jitter=0.1, sample=30000, lattices=None
):
    """Organic tiles that stay inside their province and have areas proportional to their weights.

    The step-17 grid is a scaffold: a tile's cells give its starting position (the mean of their
    centres). Inside each province the land pixels are divided among the province's tiles by an
    area-weighted Voronoi diagram (:func:`_power_diagram`), so every tile gets its share of the province
    equal to its weight over the province's summed weight, and edges never cross a province border. A
    tile broken into pieces by a winding border keeps its largest piece; the rest goes to the
    neighbouring tile it touches most.

    Parameters
    ----------
    layout : pandas.DataFrame
        ``tile``, ``country``, ``province``, ``row``, ``col`` of every grid cell.
    keys : list
        ``(country, province)`` per province index of ``label_province``.
    label_province, sea : numpy.ndarray
        Province label raster and sea mask of the geography.
    res : int
        Pixels per cell.
    weights : dict
        Weight per tile id (pseudo-tiles such as ``chem:som:3`` count 1 each).
    seed, jitter : int, float
        Seed and size (cells) of the small random offset of the starting positions.
    sample : int
        Number of pixels per province used for the diagram iterations (the final assignment uses all).
    lattices : dict or None
        ``{(country, province): [tile ids]}``: these provinces are divided into equal tiles on a square lattice
        (ids row-major) laid over the bounding box of the province's land; the seeds are the lattice points.

    Returns
    -------
    dict
        ``names`` (tile ids; the index of a tile in ``label`` is its position here), ``label`` (pixel
        raster of tile indices, -1 where there is none), and for drawn tiles (not pseudo-tiles)
        ``centres``, ``owner`` (tile id), ``province`` (index in ``keys``) and ``polys`` (outline of each
        tile, cell units, closed ring without repeated end).
    """
    rng = np.random.default_rng(seed)
    sy, sx = label_province.shape
    lattices = lattices or {}
    own = {k for k in lattices}
    on_layout = layout[
        [(c, p) not in own for c, p in zip(layout["country"], layout["province"].fillna(""))]
    ]
    names = sorted(set(on_layout["tile"]) | {t for ids in lattices.values() for t in ids})
    index = {t: i for i, t in enumerate(names)}
    country = layout["country"].to_numpy()
    prov = layout["province"].fillna("").to_numpy()
    tiles = layout["tile"].to_numpy()
    tile = np.full((sy, sx), -1, dtype=int)
    centres = {}
    for ki, k in enumerate(keys):
        rows = np.nonzero((country == k[0]) & (prov == k[1]))[0]
        if not len(rows):
            continue
        yy, xx = np.nonzero((label_province == ki) & ~sea)
        if not len(yy):
            continue
        pts = np.stack([(xx + 0.5) / res, (yy + 0.5) / res], axis=1)
        if k in lattices:
            ids = list(lattices[k])
            side = int(round(np.sqrt(len(ids))))
            lo, hi = pts.min(0), pts.max(0)
            u = (np.arange(side) + 0.5) / side
            start = np.array([[lo[0] + a * (hi[0] - lo[0]), lo[1] + b * (hi[1] - lo[1])] for b in u for a in u])
            w = np.ones(len(ids))
        else:
            ids = sorted(set(tiles[rows]), key=index.get)
            start = np.array(
                [
                    [
                        layout["col"].to_numpy()[rows[tiles[rows] == t]].mean() + 0.5,
                        layout["row"].to_numpy()[rows[tiles[rows] == t]].mean() + 0.5,
                    ]
                    for t in ids
                ]
            ) + rng.normal(0, jitter, (len(ids), 2))
            w = np.array([weights[t] for t in ids], dtype=float)
        step = max(1, len(pts) // sample)
        c, wt = _power_diagram(pts[::step], start, w / w.sum(), area=len(pts) / res**2)
        near = np.empty(len(pts), dtype=int)
        for lo in range(0, len(pts), 40000):
            d2 = ((pts[lo : lo + 40000, None, :] - c[None, :, :]) ** 2).sum(-1) - wt[None, :]
            near[lo : lo + 40000] = d2.argmin(1)
        tile[yy, xx] = np.array([index[t] for t in ids])[near]
        for j, t in enumerate(ids):
            centres[index[t]] = c[j]
    # Keep each tile in one piece.
    for i in np.unique(tile[tile >= 0]):
        comp, n = label(tile == i)
        if n < 2:
            continue
        sizes = np.bincount(comp.ravel())[1:]
        for q in range(1, n + 1):
            if q == 1 + int(sizes.argmax()):
                continue
            frag = comp == q
            ring = distance_transform_edt(~frag) <= 1.5
            around = tile[ring & ~frag & (tile != i) & (tile >= 0)]
            if len(around):
                tile[frag] = np.bincount(around).argmax()
    owner, polys, province, cen = [], [], [], []
    for i in sorted(centres):
        if names[i].startswith("chem:"):  # pseudo-tiles are lattice cells, not endpoint tiles
            continue
        mask = tile == i
        if not mask.any():
            continue
        ys, xs_ = np.nonzero(mask)
        y0, y1 = max(ys.min() - 1, 0), min(ys.max() + 2, sy)
        x0, x1 = max(xs_.min() - 1, 0), min(xs_.max() + 2, sx)
        sub = np.pad(mask[y0:y1, x0:x1].astype(float), 1)
        gen = contourpy.contour_generator(
            (np.arange(sub.shape[1]) + x0 - 1 + 0.5) / res,
            (np.arange(sub.shape[0]) + y0 - 1 + 0.5) / res,
            sub,
        )
        lines = [np.asarray(line) for line in gen.lines(0.5)]
        if not lines:
            continue
        ring = max(lines, key=len)
        if np.allclose(ring[0], ring[-1]):
            ring = ring[:-1]
        k = 7  # cyclic moving average: removes the pixel stair-steps of the raster
        ker = np.ones(k) / k
        ext = np.vstack([ring[-k:], ring, ring[:k]])
        ring = np.stack(
            [np.convolve(ext[:, d], ker, mode="same")[k:-k] for d in (0, 1)], axis=1
        )
        owner.append(names[i])
        province.append(int(label_province[mask][0]))
        polys.append(ring.round(3).tolist())
        cen.append(np.round(centres[i], 3).tolist())
    return {
        "names": names,
        "label": tile,
        "centres": cen,
        "owner": owner,
        "province": province,
        "polys": polys,
    }


def _label_at(lab, xy, res):
    """Label of the fine raster under cell-unit points ``xy`` (clipped to the raster)."""
    ny, nx = lab.shape
    ix = np.clip((xy[:, 0] * res).astype(int), 0, nx - 1)
    iy = np.clip((xy[:, 1] * res).astype(int), 0, ny - 1)
    return lab[iy, ix]


def _stripe_paths(paths, lab, a, b, res, d=STRIPE_OFFSET, window=9):
    """Parallel lines at distance ``d`` cells from each border path, split by side.

    Each path is smoothed (moving average, so the pixel stair-steps of the raster do not turn into
    a jagged offset), then offset along its normal to both sides. A path's two offsets go to
    ``stripe_a`` or ``stripe_b`` according to which territory they fall in (sampled on the label
    raster), so a stripe can be coloured with the category of the side it lies in.

    Returns
    -------
    tuple of list
        ``(stripe_a, stripe_b)``: polylines in cell units, one per usable border path.
    """
    stripe_a, stripe_b = [], []
    kernel = np.ones(window) / window
    for path in paths:
        xy = np.asarray(path, dtype=float)
        if len(xy) < window + 2:
            continue
        pad = window // 2
        padded = np.pad(xy, ((pad, pad), (0, 0)), mode="edge")
        sm = np.stack(
            [np.convolve(padded[:, k], kernel, mode="valid") for k in (0, 1)], axis=1
        )
        tangent = np.gradient(sm, axis=0)
        norm = np.hypot(tangent[:, 0], tangent[:, 1])
        normal = (
            np.stack([-tangent[:, 1], tangent[:, 0]], axis=1)
            / np.where(norm > 0, norm, 1.0)[:, None]
        )
        left, right = sm + d * normal, sm - d * normal
        sample = slice(None, None, max(1, len(sm) // 8))
        ll, lr = _label_at(lab, left[sample], res), _label_at(lab, right[sample], res)
        left_is_a = np.mean(ll == a) + np.mean(lr == b) >= np.mean(ll == b) + np.mean(
            lr == a
        )
        first, second = (left, right) if left_is_a else (right, left)
        stripe_a.append(first.round(3).tolist())
        stripe_b.append(second.round(3).tolist())
    return stripe_a, stripe_b


def _place_names(label_country, label_province, cnames, keys, res, land=None):
    """Name positions: spaced capitals per country, italic per province, along each main axis.

    Country names are placed first. A province name inside a country avoids the country's own
    name: the disc covered by the country name is excluded when looking for the province's
    interior point, and the province name is dropped if nothing roomy is left.
    """
    names = []
    taken = {}  # country index -> (cx, cy, radius_px) of its placed name
    yy_grid, xx_grid = np.mgrid[0 : label_country.shape[0], 0 : label_country.shape[1]]

    def place(mask, text, kind, avoid=None, min_cells=4):
        if land is not None:
            mask = mask & land  # names belong on land, never in the sea
        if mask.sum() < min_cells * res * res:
            return None
        # Pad so the sheet edge counts as a boundary: names must sit inside the territory.
        dist = distance_transform_edt(np.pad(mask, 1))[1:-1, 1:-1]
        search = dist.copy()
        if avoid is not None:
            ax_, ay_, r_ = avoid
            search[(xx_grid - ax_) ** 2 + (yy_grid - ay_) ** 2 < r_**2] = 0
        cy, cx = np.unravel_index(np.argmax(search), mask.shape)
        if avoid is not None and search[cy, cx] < 0.45 * res:
            return None
        yy, xx = np.nonzero(mask)
        vals, vecs = np.linalg.eigh(np.cov(np.vstack([xx, yy])))
        major = vecs[:, 1]
        angle = float(
            np.degrees(np.arctan2(-major[1], major[0]))
        )  # screen angle (y up)
        angle = angle - 180 if angle > 90 else angle + 180 if angle < -90 else angle
        length = min(float(4.0 * np.sqrt(vals[1])), 3.0 * float(search[cy, cx])) / res
        return {
            "text": text,
            "kind": kind,
            "x": round((cx + 0.5) / res, 3),
            "y": round((cy + 0.5) / res, 3),
            "angle": round(max(-45.0, min(45.0, angle)), 1),
            "length": round(length, 2),
            "area": round(float(mask.sum()) / res**2, 1),
        }

    for i, c in enumerate(cnames):
        nm = place(label_country == i, SHORT_NAMES.get(c, c), "country")
        n_prov = sum(1 for k in keys if k[0] == c and k[1])
        if nm and n_prov >= 3 and nm["area"] < 150:
            # A small country with several provinces (Chemical space): a shorter name, so that its
            # provinces still find room for theirs.
            nm["length"] = round(min(nm["length"], 0.5 * float(np.sqrt(nm["area"]))), 2)
        if nm:
            names.append(nm)
            taken[i] = (nm["x"] * res, nm["y"] * res, 0.5 * nm["length"] * res)
    for i, k in enumerate(keys):
        if not k[1]:
            continue
        ci = cnames.index(k[0])
        nm = place(
            label_province == i,
            SHORT_NAMES.get(k[1], k[1]),
            "province",
            avoid=taken.get(ci),
            min_cells=6,
        )
        if nm:
            names.append(nm)
    return names
