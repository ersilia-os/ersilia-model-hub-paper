"""Endpoints atlas, geography — turn the cell-based territory layout into a map with winding borders.

The step-17 territory layout assigns every endpoint to one square cell, so countries and provinces
are unions of squares. A map should not look like that. This module rebuilds the territories on a
fine raster: every country (and, inside it, every province) is a smoothed version of its cells, a
little seeded multi-scale noise is added so borders wind like real ones, and the territory of each
fine pixel is the highest-scoring one. Borders are then traced as polylines, one set per pair of
neighbouring territories, so each shared border is drawn exactly once.

Everything is deterministic given ``seed`` (``RANDOM_SEED`` in ``src/default.py``). Cell units are
used throughout: the grid spans ``[0, grid]`` in x (columns) and y (rows, pointing down).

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
        ``country``, ``province`` (empty string = none), ``row``, ``col`` of every endpoint.
    grid : int
        Grid side in cells.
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
        and ``label_province`` (fine rasters of indices, shape ``(grid*res, grid*res)``), ``empty``
        (boolean grid x grid, cells holding no endpoint), ``borders`` (list of dicts with ``kind``,
        ``a``, ``b`` and ``paths`` in cell units), ``names`` (list of dicts with ``text``, ``x``,
        ``y``, ``angle``, ``length``, ``kind``) and ``res``.
    """
    rows = layout["row"].to_numpy()
    cols = layout["col"].to_numpy()
    countries = layout["country"].to_numpy()
    provinces = layout["province"].fillna("").to_numpy()
    size = grid * res
    rng = np.random.default_rng(seed)

    keys = sorted(set(zip(countries, provinces)))
    cnames = sorted(set(countries))

    def score_field(sel):
        ind = np.zeros((grid, grid))
        ind[rows[sel], cols[sel]] = 1.0
        return gaussian_filter(
            np.kron(ind, np.ones((res, res))), smooth * res, mode="nearest"
        )

    def wiggle():
        return sum(a * _noise(rng, (size, size), c * res) for a, c in zip(amp, corr))

    pfield = {k: score_field((countries == k[0]) & (provinces == k[1])) for k in keys}
    cfield = {c: sum(pfield[k] for k in keys if k[0] == c) for c in cnames}
    label_country = np.argmax(np.stack([cfield[c] + wiggle() for c in cnames]), axis=0)
    label_country = _drop_islands(
        label_country, min_island * res * res, keep_largest_only=True
    )

    label_province = np.full((size, size), -1, dtype=int)
    for ci, c in enumerate(cnames):
        ks = [k for k in keys if k[0] == c]
        dom = label_country == ci
        stack = np.stack([pfield[k] + wiggle() for k in ks])
        local = np.argmax(stack, axis=0)
        glob = np.array([keys.index(k) for k in ks])[local]
        label_province = np.where(dom, glob, label_province)
        if len(ks) > 1:
            label_province = _drop_islands(
                label_province, min_island * res * res / 2, domain=dom
            )

    empty = np.ones((grid, grid), bool)
    empty[rows, cols] = False

    borders = []
    for kind, lab, allowed in (
        ("country", label_country, None),
        ("province", label_province, lambda a, b: keys[a][0] == keys[b][0]),
    ):
        for a, b in _adjacent_pairs(lab):
            if allowed is not None and not allowed(a, b):
                continue
            paths = _border_paths(lab, a, b, res)
            if paths:
                border = {"kind": kind, "a": int(a), "b": int(b), "paths": paths}
                if kind == "country":
                    border["stripe_a"], border["stripe_b"] = _stripe_paths(
                        paths, lab, a, b, res
                    )
                borders.append(border)

    names = _place_names(label_country, label_province, cnames, keys, res)
    return {
        "countries": cnames,
        "provinces": keys,
        "label_country": label_country,
        "label_province": label_province,
        "empty": empty,
        "borders": borders,
        "names": names,
        "res": res,
        "grid": grid,
        "tiles": build_tiles(layout, grid, seed=seed),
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


def build_tiles(layout, grid, seed=42, jitter=0.17):
    """Irregular (Voronoi) tiles: one per grid cell, centres jittered a little, polygons clipped to the sheet.

    A purely cosmetic alternative to square cells: the endpoint of each cell keeps its cell but is
    drawn as an irregular tile. Mirroring the centres across the four sides makes every tile a
    finite polygon that ends exactly on the sheet edge.

    Returns
    -------
    dict
        ``centres`` (one jittered centre per cell, row-major, cell units), ``owner`` (index of the
        endpoint in ``layout`` that sits in each cell, -1 for an empty cell) and ``polys`` (vertex
        lists, counter-clockwise, rounded to 2 decimals).
    """
    from scipy.spatial import Voronoi

    rng = np.random.default_rng(seed)
    cells = [(r, c) for r in range(grid) for c in range(grid)]
    centres = np.array([(c + 0.5, r + 0.5) for r, c in cells]) + rng.normal(
        0, jitter, (len(cells), 2)
    )
    centres = np.clip(centres, 0.08, grid - 0.08)
    at = {
        (int(r), int(c)): i
        for i, (r, c) in enumerate(zip(layout["row"], layout["col"]))
    }
    owner = [at.get(cell, -1) for cell in cells]
    mirrored = [centres]
    for axis, side in ((0, 0), (0, grid), (1, 0), (1, grid)):
        m = centres.copy()
        m[:, axis] = 2 * side - m[:, axis]
        mirrored.append(m)
    vor = Voronoi(np.vstack(mirrored))
    polys = []
    for i in range(len(cells)):
        v = vor.vertices[vor.regions[vor.point_region[i]]]
        order = np.argsort(
            np.arctan2(v[:, 1] - v[:, 1].mean(), v[:, 0] - v[:, 0].mean())
        )
        polys.append(v[order].round(2).tolist())
    return {"centres": centres.round(3).tolist(), "owner": owner, "polys": polys}


def _label_at(lab, xy, res):
    """Label of the fine raster under cell-unit points ``xy`` (clipped to the raster)."""
    n = lab.shape[0]
    ix = np.clip((xy[:, 0] * res).astype(int), 0, n - 1)
    iy = np.clip((xy[:, 1] * res).astype(int), 0, n - 1)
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


def _place_names(label_country, label_province, cnames, keys, res):
    """Name positions: spaced capitals per country, italic per province, along each main axis.

    Country names are placed first. A province name inside a country avoids the country's own
    name: the disc covered by the country name is excluded when looking for the province's
    interior point, and the province name is dropped if nothing roomy is left.
    """
    names = []
    taken = {}  # country index -> (cx, cy, radius_px) of its placed name
    size = label_country.shape[0]
    yy_grid, xx_grid = np.mgrid[0:size, 0:size]

    def place(mask, text, kind, avoid=None, min_cells=4):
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
        if nm:
            names.append(nm)
            taken[i] = (nm["x"] * res, nm["y"] * res, 0.5 * nm["length"] * res)
    for i, k in enumerate(keys):
        if not k[1]:
            continue
        ci = cnames.index(k[0])
        nm = place(
            label_province == i, k[1], "province", avoid=taken.get(ci), min_cells=6
        )
        if nm:
            names.append(nm)
    return names
