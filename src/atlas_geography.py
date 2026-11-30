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
                borders.append({"kind": kind, "a": int(a), "b": int(b), "paths": paths})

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
