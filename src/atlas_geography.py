"""Endpoints atlas, geography — turn the cell-based territory layout into a map with winding borders.

The step-20 territory layout assigns every endpoint to one square cell, so countries and provinces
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

import hashlib
import os
import pickle

import contourpy
import numpy as np
from scipy.ndimage import (
    distance_transform_edt,
    gaussian_filter,
    label,
)

#: Distance (cells) from a country border to the centre of its category stripe, on each side.
STRIPE_OFFSET = 0.085

#: Display names for long country names (bold title case on the map).
SHORT_NAMES = {
    "Bacterial permeability and accumulation": "Permeability",
    "Drug-likeness and synthesis": "Drug-likeness",
    "Ersilia reference library": "Reference library",
    "Medicinal chemistry (ChEMBL)": "ChEMBL",
    "Entry and efflux (Gram-negative)": "Entry and efflux",
    "Absorption, solubility and distribution": "Absorption and solubility",
    "Mycobacterial permeability": "Mycobacterial perm.",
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


def _open_labels(labels, radius_px, domain):
    """Round off tips and cut thin necks: morphological opening of every label, inside ``domain``.

    A label loses the parts of itself that a disc of ``radius_px`` cannot reach (spikes, slivers and
    peninsulas narrower than twice the radius, and the sharp corner of any wedge); the freed pixels go to
    the nearest label that kept them. Distance transforms stand in for the opening (erode, then dilate).
    """
    if radius_px <= 0:
        return labels
    removed = np.zeros(labels.shape, bool)
    for lab in np.unique(labels[domain]):
        mask = (labels == lab) & domain
        core = distance_transform_edt(np.pad(mask, 1))[1:-1, 1:-1] > radius_px
        kept = distance_transform_edt(~core) <= radius_px
        removed |= mask & ~kept
    if not removed.any():
        return labels
    out = labels.copy()
    filled = _fill_nearest(labels, ~(domain & ~removed))
    out[removed] = filled[removed]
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
    style="segments",
    open_radius=0.0,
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
    style : {"segments", "smooth"}
        ``"segments"`` (default, user decision 2026-12-05): the tiles are the cells of one power diagram over the
        whole sheet, a province is the union of its tiles and a border runs along the shared tile edges, so every
        outline is made of straight segments (``smooth``, ``amp``, ``corr`` and ``min_island`` are not used).
        ``"smooth"``: the earlier winding territories from noisy score fields, with tiles cut inside them.

    Returns
    -------
    dict
        ``countries`` / ``provinces`` (names, provinces as ``(country, province)``), ``label_country``
        and ``label_province`` (fine rasters of indices, shape ``(rows*res, cols*res)``), ``empty``
        (boolean rows x cols, cells holding no endpoint), ``borders`` (list of dicts with ``kind``,
        ``a``, ``b`` and ``paths`` in cell units), ``names`` (list of dicts with ``text``, ``x``,
        ``y``, ``angle``, ``length``, ``kind``) and ``res``.
    """
    if style == "segments":
        return _build_segment_geography(
            layout, grid, lattices=lattices, res=res, seed=seed
        )
    # A layout in sub-cells (step 20 since 2026-12-15) gives row and col in cells and the sub-cell side ``size``.
    sub = round(1.0 / layout["size"].iloc[0]) if "size" in layout else 1
    if res % sub:
        raise ValueError(
            f"res ({res}) must be a multiple of the sub-cells per cell ({sub})"
        )
    rows = np.rint(layout["row"].to_numpy() * sub).astype(int)
    cols = np.rint(layout["col"].to_numpy() * sub).astype(int)
    countries = layout["country"].to_numpy()
    provinces = layout["province"].fillna("").to_numpy()
    nr, nc = (grid, grid) if np.isscalar(grid) else tuple(grid)
    size = (nr * res, nc * res)
    rng = np.random.default_rng(seed)

    keys = sorted(set(zip(countries, provinces)))
    cnames = sorted(set(countries))

    # Sea first: territories are shaped on land only, so a large empty sea does not claim land pieces.
    empty = np.ones((nr, nc), bool)
    empty[rows // sub, cols // sub] = False
    sea, sea_rings = build_sea(empty, res, seed=seed)
    land = ~sea

    def score_field(sel):
        ind = np.zeros((nr * sub, nc * sub))
        ind[rows[sel], cols[sel]] = 1.0
        return gaussian_filter(
            np.kron(ind, np.ones((res // sub, res // sub))),
            smooth * res,
            mode="nearest",
        )

    def wiggle():
        return sum(a * _noise(rng, size, c * res) for a, c in zip(amp, corr))

    pfield = {k: score_field((countries == k[0]) & (provinces == k[1])) for k in keys}
    cfield = {c: sum(pfield[k] for k in keys if k[0] == c) for c in cnames}
    label_country = np.argmax(np.stack([cfield[c] + wiggle() for c in cnames]), axis=0)
    label_country = _drop_islands(
        label_country, min_island * res * res, domain=land, keep_largest_only=True
    )
    label_country = _open_labels(label_country, open_radius * res, land)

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
                label_province,
                min_island * res * res / 2,
                domain=dom & land,
                keep_largest_only=True,  # a province is one region: pieces cut off by the border noise go to the neighbour
            )
            label_province = _open_labels(label_province, open_radius * res, dom & land)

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
    layout,
    keys,
    label_province,
    sea,
    res,
    weights,
    seed=42,
    jitter=0.1,
    sample=30000,
    lattices=None,
):
    """Organic tiles that stay inside their province and have areas proportional to their weights.

    The step-20 grid is a scaffold: a tile's cells give its starting position (the mean of their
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
        [
            (c, p) not in own
            for c, p in zip(layout["country"], layout["province"].fillna(""))
        ]
    ]
    names = sorted(
        set(on_layout["tile"]) | {t for ids in lattices.values() for t in ids}
    )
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
            start = np.array(
                [
                    [lo[0] + a * (hi[0] - lo[0]), lo[1] + b * (hi[1] - lo[1])]
                    for b in u
                    for a in u
                ]
            )
            w = np.ones(len(ids))
        else:
            ids = sorted(set(tiles[rows]), key=index.get)
            half = layout["size"].to_numpy()[rows] / 2 if "size" in layout else 0.5
            start = np.array(
                [
                    [
                        (layout["col"].to_numpy()[rows] + half)[
                            tiles[rows] == t
                        ].mean(),
                        (layout["row"].to_numpy()[rows] + half)[
                            tiles[rows] == t
                        ].mean(),
                    ]
                    for t in ids
                ]
            ) + rng.normal(0, jitter, (len(ids), 2))
            w = np.array([weights[t] for t in ids], dtype=float)
        step = max(1, len(pts) // sample)
        c, wt = _power_diagram(pts[::step], start, w / w.sum(), area=len(pts) / res**2)
        near = np.empty(len(pts), dtype=int)
        for lo in range(0, len(pts), 40000):
            d2 = ((pts[lo : lo + 40000, None, :] - c[None, :, :]) ** 2).sum(-1) - wt[
                None, :
            ]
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
    lattice_polys, lattice_province = (
        [],
        [],
    )  # Chemical space SOM cells, kept apart from the tiles
    for i in sorted(centres):
        is_cell = names[i].startswith(
            "chem:"
        )  # pseudo-tiles are lattice cells, not endpoint tiles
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
        if is_cell:
            lattice_polys.append(ring.round(3).tolist())
            lattice_province.append(int(label_province[mask][0]))
            continue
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
        "lattice_polys": lattice_polys,
        "lattice_province": lattice_province,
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


#: Clearance (cells) wanted between two names, as the sum of their half-heights.
NAME_CLEARANCE = 0.8


def _name_segment(nm):
    """End points (cell units, y down) of the line a name is set along."""
    half = 0.5 * nm["length"]
    a = np.radians(nm["angle"])
    d = np.array([np.cos(a), -np.sin(a)]) * half
    c = np.array([nm["x"], nm["y"]])
    return c - d, c + d


def _seg_distance(p, q, r, s):
    """Smallest distance between segments ``pq`` and ``rs``."""

    def cross(a, b):
        return a[0] * b[1] - a[1] * b[0]

    d1, d2 = q - p, s - r
    den = cross(d1, d2)
    if abs(den) > 1e-12:
        t = cross(r - p, d2) / den
        u = cross(r - p, d1) / den
        if 0 <= t <= 1 and 0 <= u <= 1:
            return 0.0

    def point_seg(x, a, b):
        ab = b - a
        t = np.clip(((x - a) @ ab) / max(ab @ ab, 1e-12), 0, 1)
        return float(np.linalg.norm(x - (a + t * ab)))

    return min(
        point_seg(p, r, s), point_seg(q, r, s), point_seg(r, p, q), point_seg(s, p, q)
    )


def _clear_country_names(countries, prov_names, label_country, land, res):
    """Move or shorten country names that run into other names.

    A name is a line segment (its position, angle and length); two names clash when their segments come
    closer than ``NAME_CLEARANCE`` cells. A clashing country name looks, inside its own territory, for a position,
    an angle (its own, 0 or +-45 degrees) and a length (100, 85 or 70 % of the room) that clear every other
    name, and takes the one with the most room; if nothing clears, it stays where it was.
    """
    others_fixed = [_name_segment(nm) for nm in prov_names]

    def worst(nm, skip=None):
        a, b = _name_segment(nm)
        segs = others_fixed + [
            _name_segment(o) for k, o in countries.items() if o is not nm
        ]
        return min((_seg_distance(a, b, c, d) for c, d in segs), default=9.0)

    for ci, nm in countries.items():
        if worst(nm) >= NAME_CLEARANCE:
            continue
        mask = (label_country == ci) & land
        dist = distance_transform_edt(np.pad(mask, 1))[1:-1, 1:-1] / res
        step = max(1, res // 4)
        ys, xs = np.nonzero(mask[::step, ::step])
        cands = [
            ((x * step + 0.5) / res, (y * step + 0.5) / res) for y, x in zip(ys, xs)
        ]
        best, best_score = None, -1.0
        for shrink in (1.0, 0.85, 0.7):
            for ang in (nm["angle"], 0.0, 45.0, -45.0):
                for cx, cy in cands:
                    trial = {
                        **nm,
                        "x": cx,
                        "y": cy,
                        "angle": ang,
                        "length": nm["length"] * shrink,
                    }
                    a, b = _name_segment(trial)
                    ends = np.array([a + (b - a) * f for f in (0, 0.25, 0.5, 0.75, 1)])
                    inside = [
                        dist[
                            min(int(e[1] * res), dist.shape[0] - 1),
                            min(int(e[0] * res), dist.shape[1] - 1),
                        ]
                        for e in ends
                    ]
                    if min(inside) < 0.45:
                        continue
                    margin = worst(trial) - NAME_CLEARANCE
                    if margin < 0:
                        continue
                    score = min(margin, 1.0) + 0.2 * min(inside)
                    if score > best_score:
                        best, best_score = trial, score
            if best is not None:
                break
        if best is not None:
            nm.update(
                x=round(best["x"], 3),
                y=round(best["y"], 3),
                angle=round(best["angle"], 1),
                length=round(best["length"], 2),
            )


def _place_names(label_country, label_province, cnames, keys, res, land=None):
    """Name positions: italic per province along its main axis, bold title case per country.

    Province names are placed first, each at the roomiest interior point of its territory, so that every
    province gets a name. A country name then avoids the discs covered by the names of its own provinces
    and, if nothing roomy is left, takes its roomiest point regardless.
    """
    names = []
    yy_grid, xx_grid = np.mgrid[0 : label_country.shape[0], 0 : label_country.shape[1]]

    def place(mask, text, kind, avoid=(), min_cells=4, floor=0.45):
        if land is not None:
            mask = mask & land  # names belong on land, never in the sea
        if mask.sum() < min_cells * res * res:
            return None
        # Pad so the sheet edge counts as a boundary: names must sit inside the territory.
        dist = distance_transform_edt(np.pad(mask, 1))[1:-1, 1:-1]
        search = dist.copy()
        for ax_, ay_, r_ in avoid:
            search[(xx_grid - ax_) ** 2 + (yy_grid - ay_) ** 2 < r_**2] = 0
        cy, cx = np.unravel_index(np.argmax(search), mask.shape)
        if avoid and search[cy, cx] < floor * res:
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

    prov = []  # (country index, province index, name)
    discs = {}  # country index -> discs (x, y, radius in px) of the names of its provinces

    def disc(nm):
        return nm["x"] * res, nm["y"] * res, max(0.5 * nm["length"], 1.2) * res

    for i, k in enumerate(keys):
        if (
            not k[1] or k[1] == k[0]
        ):  # no province, or a country that is its own only province
            continue
        nm = place(
            label_province == i, SHORT_NAMES.get(k[1], k[1]), "province", min_cells=3
        )
        if nm:
            ci = cnames.index(k[0])
            prov.append((ci, i, nm))
            discs.setdefault(ci, []).append(disc(nm))
    countries = {}
    for i, c in enumerate(cnames):
        text = SHORT_NAMES.get(c, c)
        nm = place(label_country == i, text, "country", avoid=discs.get(i, ()))
        if nm is None:  # little room left: accept a tighter fit, then any fit
            nm = place(
                label_country == i, text, "country", avoid=discs.get(i, ()), floor=0.1
            )
        if nm is None:
            nm = place(label_country == i, text, "country")
        n_prov = sum(1 for k in keys if k[0] == c and k[1])
        if nm and n_prov >= 3 and nm["area"] < 150:
            # A small country with several provinces (Chemical space): a shorter name, so that it
            # stays clear of the names of its provinces.
            nm["length"] = round(min(nm["length"], 0.5 * float(np.sqrt(nm["area"]))), 2)
        if nm:
            countries[i] = nm
    # A province name that touches its country's name moves to the roomiest point clear of it.
    for k, (ci, i, nm) in enumerate(prov):
        cn = countries.get(ci)
        if cn is None:
            continue
        cx, cy, cr = disc(cn)
        px, py, pr = disc(nm)
        if (cx - px) ** 2 + (cy - py) ** 2 < (cr + pr) ** 2:
            moved = place(
                label_province == i,
                nm["text"],
                "province",
                min_cells=3,
                avoid=[(cx, cy, cr + 0.5 * res)],
                floor=0.1,
            )
            if moved:
                prov[k] = (ci, i, moved)
    _clear_country_names(countries, [nm for _, _, nm in prov], label_country, land, res)
    names += [nm for _, _, nm in prov] + list(countries.values())
    return names


# --- Straight-segment geography (style="segments") -----------------------------------------------------------


def _clip_halfplane(poly, normal, offset):
    """Sutherland-Hodgman: the part of convex polygon ``poly`` (list of (x, y)) with ``normal . p <= offset``."""
    out = []
    n = len(poly)
    for i in range(n):
        p, q = poly[i], poly[(i + 1) % n]
        dp = normal[0] * p[0] + normal[1] * p[1] - offset
        dq = normal[0] * q[0] + normal[1] * q[1] - offset
        if dp <= 0:
            out.append(p)
        if (dp < 0 < dq) or (dq < 0 < dp):
            t = dp / (dp - dq)
            out.append((p[0] + t * (q[0] - p[0]), p[1] + t * (q[1] - p[1])))
    return out


def _power_cells(seeds, weights, width, height, n_near=30):
    """Exact cells (convex polygons, cell units) of the power diagram of ``seeds`` inside ``[0,width] x [0,height]``.

    A point belongs to seed ``i`` when ``|p - c_i|^2 - w_i`` is smallest; the border between ``i`` and ``j`` is
    the straight line ``2 p . (c_j - c_i) = |c_j|^2 - |c_i|^2 + w_i - w_j``. Each cell is the sheet clipped by
    the lines of its ``n_near`` nearest seeds.
    """
    d = ((seeds[:, None, :] - seeds[None, :, :]) ** 2).sum(-1)
    cells = []
    for i in range(len(seeds)):
        poly = [(0.0, 0.0), (width, 0.0), (width, height), (0.0, height)]
        for j in np.argsort(d[i])[1 : n_near + 1]:
            normal = 2.0 * (seeds[j] - seeds[i])
            offset = seeds[j] @ seeds[j] - seeds[i] @ seeds[i] + weights[i] - weights[j]
            poly = _clip_halfplane(poly, normal, offset)
            if len(poly) < 3:
                break
        cells.append(poly)
    return cells


def _poly_centroid(poly):
    xy = np.asarray(poly)
    x, y = xy[:, 0], xy[:, 1]
    x1, y1 = np.roll(x, -1), np.roll(y, -1)
    cross = x * y1 - x1 * y
    a = cross.sum() / 2.0
    if abs(a) < 1e-12:
        return xy.mean(0)
    return np.array([((x + x1) * cross).sum(), ((y + y1) * cross).sum()]) / (6.0 * a)


def _chain_segments(segments, stop=()):
    """Join straight segments ``((x1, y1), (x2, y2))`` that share end points into polylines.

    End points are matched after rounding to 1e-4 cells. A polyline stops where three or more segments meet
    (a junction), so borders end at the point where a third territory begins, and at any node in ``stop``.
    """
    key = lambda p: (round(p[0] * 1e4), round(p[1] * 1e4))  # noqa: E731
    adj, used, coord = {}, set(), {}
    for i, (p, q) in enumerate(segments):
        for r in (p, q):
            coord.setdefault(key(r), r)
            adj.setdefault(key(r), []).append(i)
    paths = []

    def walk(start, first):
        node, seg, path = start, first, [coord[start]]
        while seg is not None and seg not in used:
            used.add(seg)
            p, q = segments[seg]
            nxt = key(q) if key(p) == node else key(p)
            path.append(coord[nxt])
            node = nxt
            options = [e for e in adj[node] if e not in used]
            seg = (
                options[0]
                if len(adj[node]) == 2 and options and node not in stop
                else None
            )
        return path

    for node, edges in adj.items():  # open ends and junctions first
        if len(edges) != 2 or node in stop:
            for e in edges:
                if e not in used:
                    paths.append(walk(node, e))
    for i, (p, q) in enumerate(segments):  # closed loops
        if i not in used:
            paths.append(walk(key(p), i))
    return paths


def _group_chains(chains):
    """Group ``(kind, a, b, array)`` chains by their ``(kind, a, b)`` key, in sorted order."""
    groups = {}
    for kind, a, b, arr in chains:
        groups.setdefault((kind, a, b), []).append(arr)
    return sorted(groups.items())


def _build_segment_geography(
    layout,
    grid,
    lattices=None,
    res=40,
    seed=42,
    sample=6,
    smooth_iter=30,
    smooth_step=0.5,
    warp=((1.6, 0.26), (0.7, 0.12), (0.3, 0.045)),
    max_seg=0.18,
):
    """Geography made of straight segments: one power diagram of all tiles; provinces and countries are unions.

    Each tile's target area is its number of layout cells (the cells a province's lattice tiles share are
    divided equally), so a province's area is its cell count, as in the grid layout. Seeds start at the mean
    position of a tile's cells (a lattice's seeds on a regular lattice over its cells' bounding box), then the
    weights (and, for the first iterations, the seeds) are adjusted until every tile holds its target share
    (:func:`_power_diagram`). Borders are the shared edges between tiles of different countries or provinces.
    The vertices of every border chain are then smoothed (``smooth_iter`` Laplacian steps of size ``smooth_step``,
    junctions and sheet edges pinned): the shared vertices move for both tiles, so tiles and borders still
    coincide, and the spikes where small and large tiles interlock disappear. Finally every shared edge is cut
    into pieces of at most ``max_seg`` cells and the whole diagram is warped by one smooth displacement field
    (``warp``: ``(correlation length in cells, amplitude in cells)`` per octave; zero on the sheet edge), so
    borders and tile outlines are short straight segments that meander like map lines. A field that varies
    slowly compared with the tiles keeps the topology, and shared vertices move together.
    """
    rng = np.random.default_rng(seed)
    nr, nc = (grid, grid) if np.isscalar(grid) else tuple(grid)
    lattices = lattices or {}
    country = layout["country"].to_numpy()
    prov = layout["province"].fillna("").to_numpy()
    tile_of = layout["tile"].to_numpy()
    keys = sorted(set(zip(country, prov)))
    cnames = sorted(set(country))
    empty = np.ones((nr, nc), bool)
    empty[layout["row"].to_numpy(), layout["col"].to_numpy()] = False
    sea, sea_rings = build_sea(empty, res, seed=seed)

    names, seeds, area, owner_key = [], [], [], []
    for k in keys:
        sel = (country == k[0]) & (prov == k[1])
        cx = layout["col"].to_numpy()[sel] + 0.5
        cy = layout["row"].to_numpy()[sel] + 0.5
        if k in lattices:
            ids = list(lattices[k])
            side = int(round(np.sqrt(len(ids))))
            u = (np.arange(side) + 0.5) / side
            x0, y0 = cx.min() - 0.5, cy.min() - 0.5
            wx, wy = cx.max() - cx.min() + 1.0, cy.max() - cy.min() + 1.0
            for j, (b, a) in enumerate((b, a) for b in u for a in u):
                # A regular lattice over the province's bounding box, then every point outside the
                # province's own grid cells moves to the nearest point inside them, so the SOM cells
                # stay in their country; the power diagram then evens out their areas.
                pt = np.array([x0 + a * wx, y0 + b * wy])
                lo = np.stack([cx - 0.5, cy - 0.5], axis=1)
                clamped = np.clip(pt, lo, lo + 1.0)
                best = clamped[((clamped - pt) ** 2).sum(1).argmin()]
                names.append(ids[j])
                seeds.append(best.tolist())
                area.append(sel.sum() / len(ids))
                owner_key.append(k)
            # Spread the lattice evenly over the province's grid cells (Lloyd relaxation on the cells' points):
            # projected points pile up along the edge and would leave the middle to the neighbours.
            n0 = len(seeds) - len(ids)
            sub = (np.arange(8) + 0.5) / 8
            region = np.array(
                [
                    [x - 0.5 + u_, y - 0.5 + v_]
                    for x, y in zip(cx, cy)
                    for u_ in sub
                    for v_ in sub
                ]
            )
            cur = np.array(seeds[n0:])
            for _ in range(40):
                near = ((region[:, None, :] - cur[None, :, :]) ** 2).sum(-1).argmin(1)
                for q in range(len(cur)):
                    if (near == q).any():
                        cur[q] = 0.5 * cur[q] + 0.5 * region[near == q].mean(0)
            seeds[n0:] = cur.tolist()
        else:
            for t in sorted(set(tile_of[sel])):
                m = tile_of[sel] == t
                names.append(t)
                mean = np.array([cx[m].mean(), cy[m].mean()])
                own = np.stack([cx[m], cy[m]], axis=1)
                # A tile with scattered cells has a mean that can fall in another country: keep the mean only
                # if it lies on one of the tile's own cells, otherwise take the nearest of them.
                if np.abs(own - mean).max(1).min() > 0.5:
                    mean = own[((own - mean) ** 2).sum(1).argmin()]
                seeds.append(mean.tolist())
                area.append(float(m.sum()))
                owner_key.append(k)
    seeds = np.asarray(seeds) + rng.normal(0, 0.05, (len(seeds), 2))
    area = np.asarray(area)

    # Weighted diagram: area-proportional shares of the land, found on a regular sample of the sheet.
    sy_, sx_ = int(nr * sample), int(nc * sample)
    gx = (np.arange(sx_) + 0.5) / sample
    gy = (np.arange(sy_) + 0.5) / sample
    pts = np.stack(np.meshgrid(gx, gy), axis=-1).reshape(-1, 2)
    land_pts = ~sea[
        np.clip((pts[:, 1] * res).astype(int), 0, nr * res - 1),
        np.clip((pts[:, 0] * res).astype(int), 0, nc * res - 1),
    ]
    c, w = _power_diagram(
        pts[land_pts],
        seeds,
        area / area.sum(),
        area=float(land_pts.mean() * nr * nc),
        lloyd=8,
    )
    cells = _power_cells(c, w, nc, nr)

    # Label rasters, by the same rule as the polygons.
    key_index = {k: i for i, k in enumerate(keys)}
    t_prov = np.array([key_index[k] for k in owner_key])
    t_country = np.array([cnames.index(k[0]) for k in owner_key])
    ny, nx = nr * res, nc * res
    px = (np.arange(nx) + 0.5) / res
    py = (np.arange(ny) + 0.5) / res
    label_tile = np.empty((ny, nx), dtype=int)
    cf, wf = c.astype(np.float32), w.astype(np.float32)
    for r0 in range(0, ny, 16):
        r1 = min(ny, r0 + 16)
        gx_, gy_ = np.meshgrid(px, py[r0:r1])
        flat = np.stack([gx_.ravel(), gy_.ravel()], axis=1).astype(np.float32)
        d2 = ((flat[:, None, :] - cf[None, :, :]) ** 2).sum(-1) - wf[None, :]
        label_tile[r0:r1] = d2.argmin(1).reshape(r1 - r0, nx)
    label_province = t_prov[label_tile]
    label_country = t_country[label_tile]

    # Borders: edges shared by two tiles of different provinces or countries.
    edge_tiles, edge_xy = {}, {}
    key = lambda p: (round(p[0] * 1e4), round(p[1] * 1e4))  # noqa: E731
    for t, poly in enumerate(cells):
        for i in range(len(poly)):
            p, q = poly[i], poly[(i + 1) % len(poly)]
            kp, kq = key(p), key(q)
            if kp == kq:
                continue
            e = (kp, kq) if kp < kq else (kq, kp)
            edge_tiles.setdefault(e, []).append(t)
            edge_xy[e] = (p, q)
    by_pair = {}
    for e, ts in edge_tiles.items():
        if len(ts) != 2:
            continue
        ta, tb = ts
        if t_country[ta] != t_country[tb]:
            a, b = sorted((int(t_country[ta]), int(t_country[tb])))
            by_pair.setdefault(("country", a, b), []).append(edge_xy[e])
        elif t_prov[ta] != t_prov[tb]:
            a, b = sorted((int(t_prov[ta]), int(t_prov[tb])))
            by_pair.setdefault(("province", a, b), []).append(edge_xy[e])
    # Junctions (nodes where other than two border segments meet, including the sheet edge) stay put.
    degree = {}
    for segs in by_pair.values():
        for p, q in segs:
            for r in (p, q):
                degree[key(r)] = degree.get(key(r), 0) + 1
    fixed = {k for k, d in degree.items() if d != 2}
    chains, moved = [], {}
    for (kind, a, b), segs in sorted(by_pair.items()):
        for path in _chain_segments(segs, stop=fixed):
            arr = np.asarray(path, dtype=float)
            node_keys = [key(p) for p in path]
            for _ in range(smooth_iter if len(arr) > 2 else 0):
                arr[1:-1] += smooth_step * (0.5 * (arr[:-2] + arr[2:]) - arr[1:-1])
            for k_, p in zip(node_keys[1:-1], arr[1:-1]):
                moved[k_] = (float(p[0]), float(p[1]))
            chains.append((kind, a, b, arr))
    cells = [[moved.get(key(p), p) for p in poly] for poly in cells]

    # Warp: cut every shared edge into short pieces and displace all points by one smooth field.
    from scipy.ndimage import map_coordinates

    wres = 16
    wrng = np.random.default_rng(seed + 3)
    field = np.zeros((2, nr * wres, nc * wres))
    for sigma, amp in warp:
        for d_ in (0, 1):
            field[d_] += amp * _noise(wrng, field.shape[1:], sigma * wres)

    def displaced(pts):
        pts = np.asarray(pts, dtype=float)
        at = np.array([pts[:, 1] * wres - 0.5, pts[:, 0] * wres - 0.5])
        shift = np.stack(
            [map_coordinates(field[d_], at, order=1, mode="nearest") for d_ in (0, 1)],
            axis=1,
        )
        edge = np.minimum.reduce([pts[:, 0], nc - pts[:, 0], pts[:, 1], nr - pts[:, 1]])
        return pts + shift * np.clip(edge / 0.8, 0.0, 1.0)[:, None]

    xy_of = {key(p): p for poly in cells for p in poly}
    dense = {}

    def dense_edge(ka, kb):
        """Warped points from ``ka`` to ``kb`` (both included), the same for both tiles that share the edge."""
        ek = (ka, kb) if ka < kb else (kb, ka)
        if ek not in dense:
            a, b = np.asarray(xy_of[ek[0]]), np.asarray(xy_of[ek[1]])
            n = max(1, int(np.ceil(np.hypot(*(b - a)) / max_seg)))
            dense[ek] = displaced(a + np.linspace(0, 1, n + 1)[:, None] * (b - a))
        return dense[ek] if ka == ek[0] else dense[ek][::-1]

    rings = []
    for poly in cells:
        ring = []
        for i in range(len(poly)):
            kp, kq = key(poly[i]), key(poly[(i + 1) % len(poly)])
            if kp != kq:
                ring.extend(map(tuple, dense_edge(kp, kq)[:-1]))
        rings.append(ring)
    cells = rings
    chains = [
        (
            kind,
            a,
            b,
            np.vstack(
                [
                    np.vstack(
                        [
                            dense_edge(key(arr[i]), key(arr[i + 1]))[:-1]
                            for i in range(len(arr) - 1)
                        ]
                    ),
                    dense_edge(key(arr[-2]), key(arr[-1]))[-1:],
                ]
            ),
        )
        for kind, a, b, arr in chains
    ]

    # Label rasters follow the smoothed polygons (the power-distance rasters above only fill any gap).
    from matplotlib.path import Path as _Path

    for t, poly in enumerate(cells):
        if len(poly) < 3:
            continue
        xy = np.asarray(poly)
        c0 = np.maximum((xy.min(0) * res).astype(int) - 1, 0)
        c1 = np.minimum((xy.max(0) * res).astype(int) + 2, [nx, ny])
        gx_, gy_ = np.meshgrid(px[c0[0] : c1[0]], py[c0[1] : c1[1]])
        inside = _Path(xy).contains_points(np.stack([gx_.ravel(), gy_.ravel()], axis=1))
        sub = label_tile[c0[1] : c1[1], c0[0] : c1[0]]
        sub[inside.reshape(sub.shape)] = t
    label_province = t_prov[label_tile]
    label_country = t_country[label_tile]

    borders = []
    for (kind, a, b), group in _group_chains(chains):
        paths = [arr.round(3).tolist() for arr in group]
        border = {"kind": kind, "a": a, "b": b, "paths": paths}
        if kind == "country":
            border["stripe_a"], border["stripe_b"] = _stripe_paths(
                paths, label_country, a, b, res, window=1
            )
        borders.append(border)

    names_txt = _place_names(label_country, label_province, cnames, keys, res, ~sea)
    own, polys, province, cen, lat_polys, lat_province = [], [], [], [], [], []
    for t, poly in enumerate(cells):
        if len(poly) < 3:
            continue
        ring = np.asarray(poly).round(3).tolist()
        if names[t].startswith("chem:"):
            lat_polys.append(ring)
            lat_province.append(int(t_prov[t]))
            continue
        own.append(names[t])
        province.append(int(t_prov[t]))
        polys.append(ring)
        cen.append(np.round(_poly_centroid(poly), 3).tolist())
    tiles = {
        "names": names,
        "label": label_tile,
        "centres": cen,
        "owner": own,
        "province": province,
        "polys": polys,
        "lattice_polys": lat_polys,
        "lattice_province": lat_province,
    }
    return {
        "countries": cnames,
        "provinces": keys,
        "label_country": label_country,
        "label_province": label_province,
        "empty": empty,
        "borders": borders,
        "names": names_txt,
        "res": res,
        "shape": (nr, nc),
        "sea": sea_rings,
        "sea_mask": sea,
        "tiles": tiles,
        "label_tile": label_tile,
        "tile_names": names,
    }


#: Cache of :func:`atlas_geography` results (not tracked by git or eosvc). Building the geography takes about a
#: minute; a cached one loads in about a second.
GEOGRAPHY_CACHE_DIR = os.path.join(
    os.path.dirname(os.path.abspath(__file__)), "..", "tmp", "atlas_geography_cache"
)


def _geography_cache_key(layout, weights, lattices, params):
    """SHA-256 of everything the geography depends on, including this module's source code."""
    h = hashlib.sha256()
    h.update(layout.sort_values(list(layout.columns)).to_csv(index=False).encode())
    h.update(repr(sorted(weights.items())).encode())
    h.update(repr(sorted(lattices.items())).encode())
    h.update(repr(sorted(params.items())).encode())
    with open(os.path.abspath(__file__), "rb") as fh:
        h.update(fh.read())
    return h.hexdigest()[:24]


def atlas_geography(layout, tiles, use_cache=True):
    """The atlas geography of steps 22, 26 and 28: :func:`build_geography` with the settings of ``src/default.py``.

    One place for the call, so the terrain maps (step 22) and the pipeline maps (step 28) always draw the same
    territories. The result is cached in ``GEOGRAPHY_CACHE_DIR`` under a hash of the layout, the tile weights,
    the settings and this module's source, so a change to any of them builds it again.

    Parameters
    ----------
    layout : pandas.DataFrame
        Step 20's ``20_atlas_layout.csv``.
    tiles : pandas.DataFrame
        Step 20's ``20_tiles.csv`` (``tile``, ``weight``).
    use_cache : bool
        Read and write the cache. False always builds.

    Returns
    -------
    dict
        As :func:`build_geography`.
    """
    from default import (
        ATLAS_CHEM_COUNTRY,
        ATLAS_CHEM_LATTICE,
        ATLAS_CHEM_PROVINCES,
        ATLAS_GEO_OPEN,
        ATLAS_GEO_RES,
        ATLAS_GEO_SEED,
        ATLAS_GEO_SMOOTH,
    )

    weights = dict(zip(tiles["tile"], tiles["weight"]))
    weights.update({t: 1.0 for t in layout["tile"] if t.startswith("chem:")})
    lattices = {
        (ATLAS_CHEM_COUNTRY, province): [
            f"chem:{model}:{i}" for i in range(ATLAS_CHEM_LATTICE**2)
        ]
        for province, model in ATLAS_CHEM_PROVINCES
    }
    grid = int(
        np.ceil((layout[["row", "col"]].max(axis=1) + layout.get("size", 1.0)).max())
    )
    params = {
        "res": ATLAS_GEO_RES,
        "seed": ATLAS_GEO_SEED,
        "smooth": ATLAS_GEO_SMOOTH,
        "open_radius": ATLAS_GEO_OPEN,
        "style": "smooth",
    }
    path = os.path.join(
        GEOGRAPHY_CACHE_DIR,
        _geography_cache_key(layout, weights, lattices, params) + ".pkl",
    )
    if use_cache and os.path.exists(path):
        with open(path, "rb") as fh:  # written by this function only
            return pickle.load(fh)
    geo = build_geography(
        layout, (grid, grid), weights=weights, lattices=lattices, **params
    )
    if use_cache:
        os.makedirs(GEOGRAPHY_CACHE_DIR, exist_ok=True)
        tmp = path + ".part"
        with open(tmp, "wb") as fh:
            pickle.dump(geo, fh, protocol=pickle.HIGHEST_PROTOCOL)
        os.replace(tmp, path)
    return geo
